# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Failure attribution: proxy transport vs KV lease expiry vs NIXL failure.

Run with the workload Python:
    $WORKLOAD_PYTHON -m unittest research/prefill_pd/tests/test_error_classification.py
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

from error_classification import (  # noqa: E402
    classify_attempt,
    classify_client_error,
    proxy_errors,
    split_log,
)

COUNTERS = (
    "nixl_num_failed_transfers_total",
    "nixl_num_failed_notifications_total",
    "nixl_num_kv_expired_reqs_total",
    "nixl_num_notifications_after_expiry_total",
)
CONFIG = 'PD_PROXY_CONFIG {"keepalive_expiry_s": 2.0}\n'


def proxy_error(leg, kind="transport", type_="ReadError", status=None):
    record = {"leg": leg, "kind": kind, "type": type_, "status": status}
    return f"PD_PROXY_ERROR {json.dumps(record)}\n"


def make_attempt(root, proxy="", prefill="", decode="", after=None, offsets=True):
    """Attempt directory whose logs end with noisy shutdown output."""
    shutdown = "INFO:     Shutting down\nERROR shutdown noise\nTraceback (most recent\n"
    logs = {"proxy.log": proxy, "prefill.log": prefill, "decode.log": decode}
    for name, runtime in logs.items():
        (root / name).write_text(runtime + shutdown)
    if offsets:
        sizes = {name: len(runtime.encode()) for name, runtime in logs.items()}
        (root / "log-offsets-at-shutdown.json").write_text(json.dumps(sizes))
    after = after or {}
    for role in ("prefill", "decode"):
        before_lines = [f'vllm:{c}{{engine="0"}} 0.0' for c in COUNTERS]
        after_lines = [
            f'vllm:{c}{{engine="0"}} {after.get((role, c), 0.0)}' for c in COUNTERS
        ]
        (root / f"{role}-metrics-before.txt").write_text("\n".join(before_lines))
        (root / f"{role}-metrics-after.txt").write_text("\n".join(after_lines))
    return root


class ClientErrorTest(unittest.TestCase):
    def test_categories(self):
        cases = {
            "Response payload is not completed: <TransferEncodingError: 400>": (
                "truncated_stream"
            ),
            "Incomplete streaming response": "truncated_stream",
            "500, message='Internal Server Error', url='http://x'": "http_status",
            "Server disconnected": "connection",
            "Cannot connect to host 127.0.0.1:8192 ssl:default": "connection",
            "[Errno 104] Connection reset by peer": "connection",
            "Expected 16 output tokens, but received 3": "output_mismatch",
            "{'message': 'boom', 'code': 500}": "server_error_event",
            "": "timeout_or_empty",
            None: "timeout_or_empty",
            "something new": "other",
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                self.assertEqual(classify_client_error(message), expected)


class LogWindowTest(unittest.TestCase):
    def test_recorded_offset_separates_shutdown(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "decode.log"
            path.write_text("runtime ok\nERROR during shutdown\n")
            runtime, shutdown, window = split_log(path, {"decode.log": 11})
            self.assertEqual((runtime, window), ("runtime ok\n", "recorded"))
            self.assertIn("ERROR", shutdown)

    def test_inferred_boundary_for_old_attempts(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "proxy.log"
            path.write_text("a\nINFO:     Shutting down\nERROR x\n")
            runtime, shutdown, window = split_log(path, {})
            self.assertEqual((runtime, window), ("a\n", "inferred"))
            self.assertTrue(shutdown.startswith("INFO:     Shutting down"))


class ProxyErrorTest(unittest.TestCase):
    def test_structured_lines(self):
        text = (
            CONFIG
            + proxy_error("decode") * 2
            + proxy_error("prefill", "http_status", "HTTPStatusError", 500)
        )
        p = proxy_errors(text)
        self.assertEqual(p["source"], "structured")
        self.assertEqual(p["transport"], 2)
        self.assertEqual(p["decode_total"], 2)
        self.assertEqual(p["by_leg"]["prefill"], {"http_status": 1})

    def test_upstream_toy_proxy_logs(self):
        text = (
            "Error occurred in disagg prefill proxy server - /completions endpoint\n"
            "ERROR:    Exception in ASGI application\n"
            * 1
            + "ERROR:    Exception in ASGI application\n" * 3
        )
        p = proxy_errors(text)
        self.assertEqual(p["source"], "legacy")
        self.assertEqual(p["by_leg"]["prefill"], {"unknown": 1})
        self.assertEqual(p["decode_total"], 3)
        self.assertEqual(p["transport"], 0)


class ClassifyAttemptTest(unittest.TestCase):
    def classify(self, errors=(), **kwargs):
        with tempfile.TemporaryDirectory() as d:
            return classify_attempt(make_attempt(Path(d), **kwargs), list(errors))

    def test_clean_run_ignores_shutdown_errors(self):
        c = self.classify(proxy=CONFIG, prefill="INFO ok\n", decode="INFO ok\n")
        self.assertEqual(c["classes"], [])
        self.assertEqual(set(c["runtime_log_errors"].values()), {0})
        self.assertTrue(all(n >= 2 for n in c["shutdown_log_errors"].values()))
        self.assertEqual(set(c["log_window"].values()), {"recorded"})

    def test_decode_transport_failure_potentially_explains_expiry(self):
        c = self.classify(
            ["Incomplete streaming response"] * 2,
            proxy=CONFIG + proxy_error("decode") * 2,
            prefill="WARNING Releasing expired KV blocks for request r\n" * 2,
            after={("prefill", "nixl_num_kv_expired_reqs_total"): 2.0},
        )
        self.assertEqual(
            c["classes"],
            ["proxy_transport_error", "kv_lease_expiry_potentially_explained_by_proxy"],
        )
        self.assertTrue(
            c["kv_lease_expiry"]["potentially_explained_by_decode_proxy_errors"]
        )
        self.assertEqual(c["kv_lease_expiry"]["by_role"]["prefill"], 2.0)
        self.assertEqual(c["nixl_transfer_failures"]["total"], 0)
        self.assertEqual(c["client_errors"], {"truncated_stream": 2})

    def test_expiry_without_proxy_error_is_unexplained(self):
        c = self.classify(
            proxy=CONFIG, after={("prefill", "nixl_num_kv_expired_reqs_total"): 3.0}
        )
        self.assertEqual(c["classes"], ["kv_lease_expiry_unexplained"])

    def test_nixl_transfer_failure_is_separate_from_expiry(self):
        c = self.classify(
            ["Incomplete streaming response"],
            proxy=CONFIG,
            after={
                ("decode", "nixl_num_failed_transfers_total"): 1.0,
                ("decode", "nixl_num_failed_notifications_total"): 1.0,
            },
        )
        self.assertEqual(c["classes"], ["nixl_transfer_failure"])
        self.assertEqual(c["nixl_transfer_failures"]["total"], 2.0)
        self.assertEqual(c["kv_lease_expiry"]["expired_requests"], 0)

    def test_runtime_error_before_shutdown_is_counted(self):
        c = self.classify(proxy=CONFIG, prefill="ERROR engine died\n")
        self.assertEqual(c["runtime_log_errors"]["prefill"], 1)

    def test_unattributed_failures(self):
        c = self.classify(["Server disconnected"], proxy=CONFIG)
        self.assertEqual(c["classes"], ["request_failure_unattributed"])


if __name__ == "__main__":
    unittest.main()
