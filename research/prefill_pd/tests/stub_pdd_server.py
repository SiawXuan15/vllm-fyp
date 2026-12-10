# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only stand-in for the B0 prefill worker, decode worker and proxy.

Usage: stub_pdd_server.py prefill|decode|proxy PORT

Speaks just enough of the vLLM/toy-proxy HTTP surface for run-b0-official.sh:
/health, /metrics (with cache_config_info), /healthcheck and streaming
/v1/completions. Workers print vLLM-style config and scheduler log lines.

Failure injection (environment, read at startup):
  STUB_FAIL_EVERY=K          proxy returns an error stream for every Kth request
  STUB_PREFILL_EXIT_FOR=ID   prefill exits right after its first /metrics
                             scrape (i.e. as the benchmark starts) when
                             B0_RUN_ID starts with ID
  STUB_PROXY_EXIT_AFTER=N    proxy exits after N benchmark requests
  STUB_EAGER=1               workers log enforce_eager=True
  STUB_PROXY_TRANSPORT_EVERY=K  proxy logs a decode-leg transport error and
                             truncates the stream for every Kth request
  STUB_KV_EXPIRED=N          prefill reports N expired KV leases during the run
  STUB_NIXL_FAILED=N         decode reports N failed NIXL transfers
  STUB_PROXY_KEEPALIVE=S     keepalive_expiry_s in the proxy config line (2.0)

On SIGTERM every role prints vLLM/uvicorn-style shutdown errors, as real
servers often do, before exiting; they must not count as runtime errors.
"""

import json
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROLE, PORT = sys.argv[1], int(sys.argv[2])
RUN_ID = os.environ.get("B0_RUN_ID", "")
FAIL_EVERY = int(os.environ.get("STUB_FAIL_EVERY", "0"))
PROXY_EXIT_AFTER = int(os.environ.get("STUB_PROXY_EXIT_AFTER", "0"))
EXIT_FOR = os.environ.get("STUB_PREFILL_EXIT_FOR", "")
EAGER = os.environ.get("STUB_EAGER") == "1"
TRANSPORT_EVERY = int(os.environ.get("STUB_PROXY_TRANSPORT_EVERY", "0"))
KV_EXPIRED = int(os.environ.get("STUB_KV_EXPIRED", "0"))
NIXL_FAILED = int(os.environ.get("STUB_NIXL_FAILED", "0"))
KEEPALIVE = float(os.environ.get("STUB_PROXY_KEEPALIVE", "2.0"))
LOCK = threading.Lock()
STATE = {"requests": 0, "scrapes": 0}
COUNTERS = {
    "vllm:prefix_cache_queries_total": 0.0,
    "vllm:prefix_cache_hits_total": 0.0,
    "vllm:num_preemptions_total": 0.0,
    "vllm:nixl_num_failed_transfers_total": 0.0,
    "vllm:nixl_num_failed_notifications_total": 0.0,
    "vllm:nixl_num_kv_expired_reqs_total": 0.0,
    "vllm:nixl_num_notifications_after_expiry_total": 0.0,
}


def log(line):
    print(line, flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, code, body, content_type="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/healthcheck"):
            self._send(200, b"{}")
        elif self.path == "/metrics" and ROLE != "proxy":
            with LOCK:
                lines = [
                    'vllm:cache_config_info{block_size="16",'
                    'gpu_memory_utilization="0.9",num_gpu_blocks="9838",'
                    'kv_cache_max_concurrency="2.40185546875"} 1.0'
                ]
                lines += [f'{k}{{engine="0"}} {v}' for k, v in COUNTERS.items()]
                STATE["scrapes"] += 1
                first = STATE["scrapes"] == 1
            self._send(200, ("\n".join(lines) + "\n").encode(), "text/plain")
            if first:
                # Counters move only after the "before" scrape.
                inject_counters()
            if ROLE == "prefill" and EXIT_FOR and RUN_ID.startswith(EXIT_FOR):
                threading.Timer(0.1, crash).start()
        else:
            self._send(404, b"{}")

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tokens = body.get("max_tokens", 16)
        if not body.get("stream"):
            self._send(
                200,
                json.dumps(
                    {
                        "choices": [{"text": " x" * tokens}],
                        "usage": {"prompt_tokens": 8, "completion_tokens": tokens},
                    }
                ).encode(),
            )
            return
        with LOCK:
            STATE["requests"] += 1
            n = STATE["requests"]
        if PROXY_EXIT_AFTER and n > PROXY_EXIT_AFTER:
            os._exit(3)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        if TRANSPORT_EVERY and n % TRANSPORT_EVERY == 0:
            self._event({"choices": [{"text": " x"}]})
            record = {
                "leg": "decode",
                "kind": "transport",
                "type": "ReadError",
                "status": None,
                "request_id": f"stub-{n}",
                "detail": "",
            }
            log(f"PD_PROXY_ERROR {json.dumps(record)}")
            log("ERROR:    Exception in ASGI application")
            return
        if FAIL_EVERY and n % FAIL_EVERY == 0:
            self._event({"error": {"message": "stub injected failure"}})
            self.wfile.write(b"data: [DONE]\n\n")
            return
        prompt = len(str(body.get("prompt", "")).split())
        for _ in range(tokens):
            time.sleep(0.001)
            self._event({"choices": [{"text": " x"}]})
        self._event(
            {
                "choices": [],
                "usage": {"prompt_tokens": prompt, "completion_tokens": tokens},
            }
        )
        self.wfile.write(b"data: [DONE]\n\n")

    def _event(self, obj):
        self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
        self.wfile.flush()


def inject_counters():
    with LOCK:
        if ROLE == "prefill" and KV_EXPIRED:
            COUNTERS["vllm:nixl_num_kv_expired_reqs_total"] += KV_EXPIRED
            for i in range(KV_EXPIRED):
                log(
                    f"WARNING Releasing expired KV blocks for request stub-{i} which "
                    "were retrieved by 0 remote worker(s) before lease expired."
                )
        if ROLE == "decode" and NIXL_FAILED:
            COUNTERS["vllm:nixl_num_failed_transfers_total"] += NIXL_FAILED


def shutdown(*_):
    log("INFO:     Shutting down")
    log("ERROR [core.py] EngineCore encountered an issue during shutdown")
    log("Traceback (most recent call last):")
    log("httpx.ReadError")
    os._exit(0)


def crash():
    log("ERROR stub prefill crash injected")
    os._exit(4)


def worker_logs():
    log(
        f"INFO [core.py] Initializing a V1 LLM engine with config: model='stub', "
        f"dtype=torch.bfloat16, enforce_eager={EAGER}, "
        f"compilation_config={{'mode': <CompilationMode.VLLM_COMPILE: 3>}}"
    )
    tick = 0
    while True:
        time.sleep(0.5)
        tick += 1
        with LOCK:
            COUNTERS["vllm:prefix_cache_queries_total"] += 100
            COUNTERS["vllm:prefix_cache_hits_total"] += 40
        log(
            "INFO [loggers.py] Engine 000: Avg prompt throughput: 1.0 tokens/s, "
            f"Running: {tick % 3} reqs, Waiting: 0 reqs, GPU KV cache usage: 1.5%, "
            "Prefix cache hit rate: 40.0%"
        )


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, shutdown)
    if ROLE == "proxy":
        config = {"keepalive_expiry_s": KEEPALIVE, "retries": 0}
        log(f"PD_PROXY_CONFIG {json.dumps(config)}")
    else:
        threading.Thread(target=worker_logs, daemon=True).start()
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
