#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Demonstrate the proxy/server keep-alive race and the research-proxy fix.

A uvloop/uvicorn server with timeout_keep_alive=5 (vLLM's default
VLLM_HTTP_TIMEOUT_KEEP_ALIVE) has its event loop stalled periodically, as a
loaded API server does. Clients configured like the proxy reuse an idle
pooled connection after 4.90-5.00 s. With the upstream toy proxy's limits
(HTTPX default keepalive_expiry=5.0) some reuses hit a connection the server
is closing; with the research proxy's 2.0 s none can.

Probabilistic demonstration, not a pass/fail test. Run with the vLLM
environment: .venv/bin/python research/prefill_pd/tests/reproduce_keepalive_race.py
"""

import asyncio
import collections
import importlib.util
import socket
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI

PROXY = Path(__file__).resolve().parents[1] / "proxy" / "research_proxy.py"
ROUNDS, CLIENTS = 3, 200


@asynccontextmanager
async def lifespan(app):
    async def stall():
        while True:
            await asyncio.sleep(0.03)
            time.sleep(0.03)  # block the event loop, like a busy API server

    task = asyncio.create_task(stall())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.post("/v1/completions")
async def completions():
    return {"ok": True}


def start_server():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=port,
        log_level="critical",
        loop="uvloop",
        timeout_keep_alive=5,
    )
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    return port


async def trial(port, limits, delay):
    async with httpx.AsyncClient(
        timeout=None, base_url=f"http://127.0.0.1:{port}/v1", limits=limits
    ) as client:
        (await client.post("/completions", json={})).raise_for_status()
        await asyncio.sleep(delay)
        try:
            (await client.post("/completions", json={})).raise_for_status()
            return "ok"
        except Exception as e:
            return type(e).__name__


async def main():
    spec = importlib.util.spec_from_file_location("research_proxy", PROXY)
    proxy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(proxy)
    port = start_server()
    arms = {
        "upstream toy proxy (keepalive_expiry=5.0)": httpx.Limits(
            max_connections=None, max_keepalive_connections=None
        ),
        f"research proxy (keepalive_expiry={proxy.KEEPALIVE_EXPIRY_S})": httpx.Limits(
            max_connections=None,
            max_keepalive_connections=None,
            keepalive_expiry=proxy.KEEPALIVE_EXPIRY_S,
        ),
    }
    delays = [4.90 + 0.1 * i / CLIENTS for i in range(CLIENTS)]
    for label, limits in arms.items():
        counts = collections.Counter()
        for _ in range(ROUNDS):
            counts.update(
                await asyncio.gather(*(trial(port, limits, d) for d in delays))
            )
        print(f"{label}: {dict(counts)}")


if __name__ == "__main__":
    asyncio.run(main())
