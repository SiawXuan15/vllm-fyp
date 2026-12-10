# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Research proxy: keep-alive fix, unchanged connection settings, error lines.

Run with the vLLM environment (fastapi, httpx, uvicorn):
    .venv/bin/python -m unittest research/prefill_pd/tests/test_research_proxy.py
"""

import asyncio
import contextlib
import hashlib
import importlib.util
import io
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse

REPO = Path(__file__).resolve().parents[3]
UPSTREAM = REPO / "tests/v1/kv_connector/nixl_integration/toy_proxy_server.py"
RESEARCH = REPO / "research/prefill_pd/proxy/research_proxy.py"
SERVE = REPO / "research/prefill_pd/scripts/serve-b0.sh"
POOL_FIELDS = (
    "_max_connections",
    "_max_keepalive_connections",
    "_http1",
    "_http2",
    "_retries",
    "_local_address",
    "_uds",
    "_socket_options",
)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def serve(app):
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="critical")
    )
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.02)
    return port, server


async def clients(module, prefill_port=1, decode_port=2):
    module.global_args = SimpleNamespace(
        prefiller_instances=[("127.0.0.1", prefill_port)],
        decoder_instances=[("127.0.0.1", decode_port)],
    )
    async with module.lifespan(module.app):
        yield [c["client"] for c in module.app.state.prefill_clients] + [
            c["client"] for c in module.app.state.decode_clients
        ]


def describe(client):
    pool = client._transport._pool
    return {
        "timeout": client.timeout,
        "follow_redirects": client.follow_redirects,
        "trust_env": client.trust_env,
        "headers": dict(client.headers),
        **{f: getattr(pool, f) for f in POOL_FIELDS},
    }


async def collect(module):
    out = []
    async for cs in clients(module):
        out = [(describe(c), c._transport._pool._keepalive_expiry) for c in cs]
    return out


def prefill_app(status=200):
    app = FastAPI()
    calls = []

    @app.post("/v1/completions")
    async def completions(body: dict):
        calls.append(body)
        if status != 200:
            return JSONResponse({"error": "boom"}, status_code=status)
        return {"choices": [{"text": "x"}], "kv_transfer_params": {"k": 1}}

    return app, calls


def decode_app():
    app = FastAPI()
    calls = []

    @app.post("/v1/completions")
    async def completions(body: dict):
        calls.append(body)

        async def gen():
            yield b'data: {"choices": [{"text": "y"}]}\n\n'
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app, calls


def dropping_server():
    """Accept connections and close them without a response."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    accepted = []

    def loop():
        while True:
            conn, _ = sock.accept()
            accepted.append(1)
            conn.recv(65536)
            conn.close()

    threading.Thread(target=loop, daemon=True).start()
    return sock.getsockname()[1], accepted


async def proxy_request(module, prefill_port, decode_port):
    async for _ in clients(module, prefill_port, decode_port):
        transport = httpx.ASGITransport(app=module.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://p") as c:
            try:
                r = await c.post(
                    "/v1/completions",
                    json={"model": "b0", "prompt": "hi", "max_tokens": 16},
                )
                return r.status_code, r.text
            except Exception as e:
                return None, type(e).__name__


def error_lines(text):
    return [
        json.loads(line.split(" ", 1)[1])
        for line in text.splitlines()
        if line.startswith("PD_PROXY_ERROR ")
    ]


class ResearchProxyTest(unittest.TestCase):
    def test_upstream_proxy_unchanged_and_recorded(self):
        """The research proxy records the exact upstream file it was copied from."""
        research = load(RESEARCH, "research_proxy_a")
        digest = hashlib.sha256(UPSTREAM.read_bytes()).hexdigest()
        assert digest == research.UPSTREAM_SHA256

    def test_keepalive_expiry_below_server_timeout_on_both_legs(self):
        research = load(RESEARCH, "research_proxy_b")
        upstream = load(UPSTREAM, "toy_proxy_b")
        fixed = asyncio.run(collect(research))
        original = asyncio.run(collect(upstream))
        assert len(fixed) == len(original) == 2  # one prefill + one decode client
        assert [expiry for _, expiry in fixed] == [2.0, 2.0]
        assert [expiry for _, expiry in original] == [5.0, 5.0]
        # Every other client and pool setting is identical to the upstream proxy.
        assert [d for d, _ in fixed] == [d for d, _ in original]
        assert fixed[0][0]["timeout"] == httpx.Timeout(None)
        # httpcore stores "unlimited" (None) as sys.maxsize.
        assert fixed[0][0]["_max_connections"] == sys.maxsize
        assert fixed[0][0]["_max_keepalive_connections"] == sys.maxsize

    def test_launcher_runs_research_proxy(self):
        text = SERVE.read_text()
        assert "research/prefill_pd/proxy/research_proxy.py" in text
        assert "toy_proxy_server.py" not in text

    def test_success_path_forwards_kv_params(self):
        module = load(RESEARCH, "research_proxy_c")
        papp, pcalls = prefill_app()
        dapp, dcalls = decode_app()
        (pport, _), (dport, _) = serve(papp), serve(dapp)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            status, body = asyncio.run(proxy_request(module, pport, dport))
        assert status == 200 and "[DONE]" in body
        assert pcalls[0]["max_tokens"] == 1 and pcalls[0]["stream"] is False
        assert dcalls[0]["kv_transfer_params"] == {"k": 1}
        out = out.getvalue()
        assert error_lines(out) == []
        config = json.loads(out.split("PD_PROXY_CONFIG ", 1)[1].splitlines()[0])
        assert config["keepalive_expiry_s"] == 2.0 and config["retries"] == 0

    def test_decode_transport_error_is_logged_once_without_retry(self):
        module = load(RESEARCH, "research_proxy_d")
        papp, _ = prefill_app()
        (pport, _), (dport, accepted) = serve(papp), dropping_server()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            asyncio.run(proxy_request(module, pport, dport))
        errors = error_lines(out.getvalue())
        assert [(e["leg"], e["kind"]) for e in errors] == [("decode", "transport")]
        assert errors[0]["type"] in ("RemoteProtocolError", "ReadError")
        time.sleep(0.2)
        assert len(accepted) == 1  # no retry

    def test_prefill_http_status_error_is_classified(self):
        module = load(RESEARCH, "research_proxy_e")
        papp, _ = prefill_app(status=500)
        dapp, dcalls = decode_app()
        (pport, _), (dport, _) = serve(papp), serve(dapp)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            asyncio.run(proxy_request(module, pport, dport))
        errors = error_lines(out.getvalue())
        assert [(e["leg"], e["kind"], e["status"]) for e in errors] == [
            ("prefill", "http_status", 500)
        ]
        assert dcalls == []

    def test_research_expiry_never_reuses_connection_near_server_timeout(self):
        """Idle connections older than 2 s are discarded client-side, so a reuse
        can never coincide with the server's 5 s keep-alive close."""
        research = load(RESEARCH, "research_proxy_f")
        papp, _ = prefill_app()
        port, _ = serve(papp)

        async def run(delay):
            limits = httpx.Limits(
                max_connections=None,
                max_keepalive_connections=None,
                keepalive_expiry=research.KEEPALIVE_EXPIRY_S,
            )
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}", limits=limits
            ) as c:
                await c.post("/v1/completions", json={})
                await asyncio.sleep(delay)
                pool = c._transport._pool
                reusable = [x for x in pool.connections if x.is_idle()]
                assert all(x.has_expired() for x in reusable)
                await c.post("/v1/completions", json={})

        for delay in (2.2, 3.5, 4.9):
            with self.subTest(delay=delay):
                asyncio.run(run(delay))


if __name__ == "__main__":
    unittest.main()
