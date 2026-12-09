# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Format-only mock of the vLLM endpoints used by correctness_pdd.py.

Usage: mock_vllm_server.py PORT. MOCK_SHIFT subtracts a constant from every
logprob of prompts longer than MOCK_SHIFT_MIN_LEN tokens, emulating a small
E1 numerical difference. Outputs are deterministic functions of the prompt.
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BASE_SHIFT = float(os.environ.get("MOCK_SHIFT", "0"))
MIN_LEN = int(os.environ.get("MOCK_SHIFT_MIN_LEN", "0"))
VOCAB = 60000
COUNTERS = dict.fromkeys(
    (
        "vllm:nixl_num_failed_transfers_total",
        "vllm:nixl_num_failed_notifications_total",
        "vllm:nixl_num_kv_expired_reqs_total",
        "vllm:nixl_num_notifications_after_expiry_total",
        "vllm:nixl_bytes_transferred_sum",
        "vllm:nixl_bytes_transferred_count",
        "vllm:nixl_xfer_time_seconds_count",
        "vllm:prefix_cache_queries_total",
        "vllm:prefix_cache_hits_total",
        "vllm:external_prefix_cache_queries_total",
        "vllm:external_prefix_cache_hits_total",
        "vllm:num_preemptions_total",
    ),
    0.0,
)
LOCK = threading.Lock()


def word_id(word: str) -> int:
    return 100 + sum(ord(c) * (i + 1) for i, c in enumerate(word)) % 50000


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, body: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        with LOCK:
            lines = ["# TYPE vllm:x counter", 'vllm:other_metric{a="b"} 5']
            lines += [f'{k}{{engine="0"}} {v}' for k, v in COUNTERS.items()]
        self._send(("\n".join(lines) + "\n").encode(), "text/plain")

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            ids = [word_id(w) for w in req["prompt"].split()]
            if req.get("add_special_tokens"):
                ids = [1, *ids]
            self._send(json.dumps({"tokens": ids}).encode(), "application/json")
            return
        prompt = req["prompt"]
        shift = BASE_SHIFT if len(prompt) > MIN_LEN else 0.0
        if req.get("prompt_logprobs"):
            self._send(
                json.dumps(direct_body(prompt, shift)).encode(), "application/json"
            )
            return
        with LOCK:
            blocks = len(prompt) // 16
            COUNTERS["vllm:nixl_bytes_transferred_sum"] += 1000.0 * blocks
            COUNTERS["vllm:nixl_bytes_transferred_count"] += 1
            COUNTERS["vllm:nixl_xfer_time_seconds_count"] += 1
            COUNTERS["vllm:prefix_cache_queries_total"] += len(prompt)
            COUNTERS["vllm:external_prefix_cache_queries_total"] += len(prompt)
            COUNTERS["vllm:external_prefix_cache_hits_total"] += 16 * blocks
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        seed = sum(prompt) % 997
        n = req["max_tokens"]
        for i in range(n):
            tok = (seed + i) % VOCAB
            top = {f"token_id:{tok}": -0.1 - shift}
            for j in range(1, 5):
                top[f"token_id:{(tok + 7 * j) % VOCAB}"] = -1.0 * j - shift
            choice = {
                "index": 0,
                "text": "t",
                "token_ids": [tok],
                "logprobs": {
                    "tokens": [f"token_id:{tok}"],
                    "token_logprobs": [-0.1 - shift],
                    "top_logprobs": [top],
                    "text_offset": [i],
                },
                "finish_reason": "length" if i == n - 1 else None,
            }
            if i == 0:
                choice["prompt_token_ids"] = prompt
            self._event({"choices": [choice]})
        usage = {"prompt_tokens": len(prompt), "completion_tokens": n}
        self._event({"choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")

    def _event(self, obj: dict) -> None:
        self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")


def direct_body(prompt: list[int], shift: float) -> dict:
    positions: list = [None]
    for i in range(1, len(prompt)):
        entry = {str(prompt[i]): {"logprob": -0.5 - shift, "rank": 2}}
        for rank, tok in ((1, 7), (3, 9), (4, 10), (5, 11)):
            entry[str(tok)] = {"logprob": -0.1 * rank - shift, "rank": rank}
        positions.append(entry)
    return {
        "choices": [
            {
                "index": 0,
                "text": "",
                "token_ids": [5],
                "prompt_token_ids": prompt,
                "prompt_logprobs": positions,
                "finish_reason": "length",
            }
        ],
        "usage": {"prompt_tokens": len(prompt), "completion_tokens": 1},
    }


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
