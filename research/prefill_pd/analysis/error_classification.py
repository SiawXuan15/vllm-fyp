# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attribute request failures in one benchmark attempt to their source.

Three failure sources are kept apart:

- proxy transport errors: an HTTP connection between the proxy and a worker
  failed (httpx.TransportError), per leg (prefill/decode);
- KV lease expiry: the prefill worker released KV blocks that no decode
  worker fetched in time (nixl_num_kv_expired_reqs). A failed decode leg
  always leaves its prefill KV to expire, so expiry is reported together with
  whether decode-leg proxy errors could account for it. This is a count
  comparison only; without request-level correlation it does not establish
  that the proxy errors caused the expiry;
- NIXL transfer failures: failed transfers or notifications reported by the
  connector (nixl_num_failed_transfers / nixl_num_failed_notifications).

Log text written after the runner began stopping the servers (offsets in
log-offsets-at-shutdown.json) belongs to the orderly shutdown and is counted
separately; it is never treated as a runtime error.
"""

import json
from collections import Counter

import regex as re
from analyze_bottlenecks import delta, metrics

OFFSETS = "log-offsets-at-shutdown.json"
SHUTDOWN_LINE = re.compile(r"^.*Shutting down.*$", re.M)
CLIENT_PATTERNS = (
    (
        "truncated_stream",
        re.compile(
            r"Response payload is not completed|Incomplete streaming response"
            r"|No generated text received|ContentLengthError|TransferEncodingError"
        ),
    ),
    ("http_status", re.compile(r"^\d{3}, message=")),
    (
        "connection",
        re.compile(
            r"Server disconnected|Cannot connect to host|Connection reset"
            r"|Connection refused|\[Errno \d+\]"
        ),
    ),
    ("output_mismatch", re.compile(r"Expected \d+ output tokens|Missing token usage")),
    ("server_error_event", re.compile(r"^\{.*\}$", re.S)),
)
WORKER_EVENTS = {
    "kv_lease_expired": "Releasing expired KV blocks",
    "expired_remote_read_declined": "Declining expired remote read",
    "notification_after_expiry": "Potentially invalid KV blocks",
}
ERROR_LINE = re.compile(r"^.*\b(ERROR|CRITICAL)\b.*$|^Traceback \(most recent", re.M)
NIXL = {
    "failed_transfers": "nixl_num_failed_transfers_total",
    "failed_notifications": "nixl_num_failed_notifications_total",
    "kv_expired": "nixl_num_kv_expired_reqs_total",
    "notifications_after_expiry": "nixl_num_notifications_after_expiry_total",
}


def classify_client_error(message):
    """Map a benchmark_pdd.py error string to a coarse category."""
    message = str(message or "").strip()
    if not message:
        # asyncio.TimeoutError and a few aiohttp errors have empty messages.
        return "timeout_or_empty"
    for name, pattern in CLIENT_PATTERNS:
        if pattern.search(message):
            return name
    return "other"


def split_log(path, offsets):
    """Return (runtime text, shutdown text, how the boundary was found)."""
    if not path.exists():
        return "", "", "missing"
    data = path.read_bytes()
    if path.name in offsets:
        cut = offsets[path.name]
        window = "recorded"
    else:
        # Attempts recorded before offsets existed: first shutdown message.
        match = SHUTDOWN_LINE.search(data.decode(errors="replace"))
        cut = len(match.string[: match.start()].encode()) if match else len(data)
        window = "inferred" if match else "unbounded"
    text = data.decode(errors="replace")
    head = data[:cut].decode(errors="replace")
    return head, text[len(head) :], window


def proxy_errors(runtime):
    """Count proxy upstream failures by leg and kind."""
    counts = Counter()
    types = Counter()
    if "PD_PROXY_CONFIG" in runtime:
        source = "structured"
        for line in runtime.splitlines():
            if line.startswith("PD_PROXY_ERROR "):
                rec = json.loads(line[len("PD_PROXY_ERROR ") :])
                counts[(rec["leg"], rec["kind"])] += 1
                types[f"{rec['leg']}:{rec['type']}"] += 1
    else:
        # Upstream toy proxy: prefill failures print a banner; every failure
        # (prefill or decode) ends in an uvicorn ASGI exception.
        source = "legacy"
        prefill = runtime.count("Error occurred in disagg prefill proxy server")
        asgi = runtime.count("Exception in ASGI application")
        if prefill:
            counts[("prefill", "unknown")] = prefill
        if asgi > prefill:
            counts[("decode", "unknown")] = asgi - prefill
    by_leg = {
        leg: {kind: n for (lg, kind), n in counts.items() if lg == leg}
        for leg in ("prefill", "decode")
    }
    return {
        "source": source,
        "by_leg": by_leg,
        "by_type": dict(types),
        "transport": sum(n for (_, kind), n in counts.items() if kind == "transport"),
        "total": sum(counts.values()),
        "decode_total": sum(by_leg["decode"].values()),
    }


def nixl_counters(attempt, role):
    before_path = attempt / f"{role}-metrics-before.txt"
    after_path = attempt / f"{role}-metrics-after.txt"
    if not (before_path.exists() and after_path.exists()):
        return dict.fromkeys(NIXL)
    before, after = metrics(before_path), metrics(after_path)
    return {key: delta(before, after, name) for key, name in NIXL.items()}


def classify_attempt(attempt, failed_errors):
    """Classify the failures of one attempt directory."""
    offsets_path = attempt / OFFSETS
    offsets = json.loads(offsets_path.read_text()) if offsets_path.exists() else {}
    windows, runtime_errors, shutdown_errors, events = {}, {}, {}, Counter()
    proxy = None
    for role in ("prefill", "decode", "proxy"):
        runtime, shutdown, windows[role] = split_log(attempt / f"{role}.log", offsets)
        runtime_errors[role] = len(ERROR_LINE.findall(runtime))
        shutdown_errors[role] = len(ERROR_LINE.findall(shutdown))
        if role == "proxy":
            proxy = proxy_errors(runtime)
        else:
            for key, needle in WORKER_EVENTS.items():
                events[f"{role}:{key}"] += runtime.count(needle)
    nixl = {role: nixl_counters(attempt, role) for role in ("prefill", "decode")}

    def total(key):
        return sum(nixl[r][key] or 0 for r in nixl)

    expired = total("kv_expired")
    transfer_failures = total("failed_transfers") + total("failed_notifications")
    client = Counter(classify_client_error(e) for e in failed_errors)

    classes = []
    if proxy["transport"]:
        classes.append("proxy_transport_error")
    if proxy["total"] > proxy["transport"]:
        classes.append("proxy_upstream_error")
    if expired:
        classes.append(
            "kv_lease_expiry_potentially_explained_by_proxy"
            if expired <= proxy["decode_total"]
            else "kv_lease_expiry_unexplained"
        )
    if transfer_failures:
        classes.append("nixl_transfer_failure")
    if failed_errors and not classes:
        classes.append("request_failure_unattributed")

    return {
        "log_window": windows,
        "client_errors": dict(client),
        "proxy": proxy,
        "kv_lease_expiry": {
            "expired_requests": expired,
            "by_role": {r: nixl[r]["kv_expired"] for r in nixl},
            "log_events": {k: v for k, v in events.items() if v},
            # Count-based: expiry <= decode-leg proxy errors is consistent with,
            # but does not prove, causation.
            "potentially_explained_by_decode_proxy_errors": bool(expired)
            and expired <= proxy["decode_total"],
            "attribution_basis": "counts only; not request-level causal",
        },
        "nixl_transfer_failures": {
            "total": transfer_failures,
            "by_role": {
                r: {
                    "failed_transfers": nixl[r]["failed_transfers"],
                    "failed_notifications": nixl[r]["failed_notifications"],
                }
                for r in nixl
            },
        },
        "notifications_after_expiry": total("notifications_after_expiry"),
        "runtime_log_errors": runtime_errors,
        "shutdown_log_errors": shutdown_errors,
        "classes": classes,
    }
