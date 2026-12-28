#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only retrospective validation and final analysis of the official B0
campaign (docs/official-b0.md §11).

Selection and per-run validity come from analyze_official.py (first
execution-valid attempt per run), so every number here refers to the same
attempts as the official summary. This script only reads the campaign: it
fingerprints every file before and after the analysis and writes into a new
output directory outside the campaign root.

Outputs (OUTPUT_DIR must not exist):
  retrospective-summary.json  everything below, machine-readable
  report.md                   checks, headline table and issues
  table_main.csv              publication table, "mean ± SD" strings
  table_primary.csv           TTFT and TPOT (primary metrics)
  table_secondary.csv         JCT, throughput, completion, dispatch QPS
  table_diagnostic.csv        worker resource measurements (diagnostic)
  conditions.csv              per condition: mean, SD, CV, 95% CI, min, max
  runs.csv                    per selected run: all scalar results
  arrival_timing.csv          per run: arrival error and dispatch rates
  workers.csv                 per run and role: GPU, KV, queueing, prefix cache
  nixl_metrics.csv            per run, role and metric: missing versus zero
  ttft_breakdown.csv          per condition: where client TTFT is spent
  variability.csv             per condition and metric: CV, range, class
  repetition_effects.csv      per repetition: normalized deviation
  environment.csv             per repetition: hardware and software identity
  issues.csv                  findings relevant to the E1 comparison
  campaign-fingerprint.json   SHA-256 of every campaign file (provenance)
"""

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import bisect  # noqa: E402
import csv  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import regex as re  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from analyze_bottlenecks import FETCH, LOG, config, delta, metrics  # noqa: E402
from analyze_official import (  # noqa: E402
    COMMIT,
    campaign,
    kv_capacity,
    load_manifest,
    load_traces,
)
from error_classification import OFFSETS, split_log  # noqa: E402

# Frozen QPS grid (docs/official-b0.md §2), full precision.
FROZEN_QPS = {
    "wl1": {
        0.25: 5.871909332604514,
        0.5: 11.743818665209028,
        1: 23.487637330418057,
        2: 46.975274660836114,
        3: 70.46291199125417,
        4: 93.95054932167223,
    },
    "wl2": {
        0.25: 0.05123040846634878,
        0.5: 0.10246081693269755,
        1: 0.2049216338653951,
        2: 0.4098432677307902,
        3: 0.6147649015961854,
        4: 0.8196865354615804,
    },
}
ROLES = ("prefill", "decode")
LATE_THRESHOLDS_S = (0.01, 0.1, 1.0)
CLIENT_LAG_LIMIT_S = 1.0
STATS_INTERVAL_S = 10.0
# Two-sided 95% Student t critical values t(0.975, df) for df = 1..30.
# Beyond the table no interval is computed; the normal value is never used.
T975 = {
    1: 12.706204736,
    2: 4.302652730,
    3: 3.182446305,
    4: 2.776445105,
    5: 2.570581836,
    6: 2.446911851,
    7: 2.364624252,
    8: 2.306004135,
    9: 2.262157163,
    10: 2.228138852,
    11: 2.200985160,
    12: 2.178812830,
    13: 2.160368656,
    14: 2.144786688,
    15: 2.131449546,
    16: 2.119905299,
    17: 2.109815578,
    18: 2.100922040,
    19: 2.093024054,
    20: 2.085963447,
    21: 2.079613845,
    22: 2.073873068,
    23: 2.068657610,
    24: 2.063898562,
    25: 2.059538553,
    26: 2.055529439,
    27: 2.051830516,
    28: 2.048407142,
    29: 2.045229642,
    30: 2.042272456,
}
CI_SCOPE = (
    "run-to-run variability across repetitions under the fixed arrival seed 0; "
    "not uncertainty over arrival patterns"
)
NIXL_SERIES = {
    "failed_transfers": "nixl_num_failed_transfers_total",
    "failed_notifications": "nixl_num_failed_notifications_total",
    "kv_expired_reqs": "nixl_num_kv_expired_reqs_total",
    "notifications_after_expiry": "nixl_num_notifications_after_expiry_total",
    "transfers": "nixl_xfer_time_seconds_count",
    "bytes_transferred": "nixl_bytes_transferred_sum",
}
HISTOGRAMS = (
    "e2e_request_latency_seconds",
    "time_to_first_token_seconds",
    "request_queue_time_seconds",
    "request_prefill_time_seconds",
    "request_decode_time_seconds",
    "request_inference_time_seconds",
    "inter_token_latency_seconds",
    "nixl_xfer_time_seconds",
    "nixl_post_time_seconds",
)
LOG_TIME = re.compile(
    r"\b(?:DEBUG|INFO|WARNING|ERROR|CRITICAL) (\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\b"
)
THROUGHPUT = re.compile(
    r"Avg prompt throughput: ([\d.]+) tokens/s, "
    r"Avg generation throughput: ([\d.]+) tokens/s"
)
PREEMPT = re.compile(r"Preemptions: (\d+)")
PREFIX_RATE = re.compile(r"(?<!External )Prefix cache hit rate: ([\d.]+)%")
ENGINE = re.compile(r"Initializing a V1 LLM engine \(v([^)]*)\) with config: (.*)$")
ENGINE_FIELDS = (
    "model",
    "dtype",
    "max_seq_len",
    "quantization",
    "enforce_eager",
    "kv_cache_dtype",
    "seed",
    "enable_prefix_caching",
    "enable_chunked_prefill",
    "tensor_parallel_size",
)
WORKER_LOG = {
    "kv_cache_tokens": re.compile(r"KV cache size: ([\d,]+) tokens"),
    "available_kv_memory_gib": re.compile(r"Available KV cache memory: ([\d.]+) GiB"),
    "attention_backend": re.compile(r"Using (\S+) attention backend"),
    "model_load_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
}
KEY_PACKAGES = (
    "vllm",
    "torch",
    "triton",
    "transformers",
    "flashinfer-python",
    "nixl",
    "nixl-cu12",
    "ucx-py-cu12",
    "nvidia-nccl-cu12",
    "nvidia-cuda-runtime-cu12",
    "aiohttp",
    "numpy",
)
# Fields expected to differ between repetitions (different jobs or nodes).
PER_JOB_FIELDS = {"REPETITION", "PREFILL_GPU", "DECODE_GPU", "hostname", "job_id"}
# Node-level details whose difference is reported as minor.
MINOR_ENV_FIELDS = {"vbios", "persistence_mode", "nofile_soft_effective"}
ANSI = re.compile(r"\x1b\[[0-9;]*m")


# --------------------------------------------------------------------------
# Generic helpers
# --------------------------------------------------------------------------


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return path.read_text(errors="replace") if path.exists() else None


def dist(values, scale=1.0):
    """Distribution summary; None entries are ignored."""
    v = np.array([x * scale for x in values if x is not None], dtype=float)
    if v.size == 0:
        return dict.fromkeys(
            ("n", "mean", "sd", "min", "p50", "p95", "p99", "max"), None
        ) | {"n": 0}
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else None,
        "min": float(v.min()),
        "p50": float(np.percentile(v, 50)),
        "p95": float(np.percentile(v, 95)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }


def t975(df):
    """Student t(0.975, df), or None outside the table (never a z value)."""
    return T975.get(df)


def across(values):
    """Mean, sample SD, CV and Student-t 95% CI across repetitions.

    Missing values (None) are excluded and counted; n is the number of
    available observations.
    """
    v = [x for x in values if x is not None]
    n = len(v)
    mean = statistics.mean(v) if v else None
    sd = statistics.stdev(v) if n > 1 else None
    t = t975(n - 1) if n > 1 else None
    half = t * sd / math.sqrt(n) if t is not None and sd is not None else None
    if n < 2:
        ci_note = "not computed: fewer than 2 observations"
    elif t is None:
        ci_note = f"not computed: t critical value for df={n - 1} not tabulated"
    else:
        ci_note = None
    return {
        "n": n,
        "n_missing": len(values) - n,
        "mean": mean,
        "sd": sd,
        "cv": sd / abs(mean) if sd is not None and mean else None,
        "t_crit": t,
        "ci95_half": half,
        "ci95_low": mean - half if half is not None else None,
        "ci95_high": mean + half if half is not None else None,
        "ci95_note": ci_note,
        "min": min(v, default=None),
        "max": max(v, default=None),
        "range_rel": (max(v) - min(v)) / abs(mean) if n > 1 and mean else None,
        "values": values,
    }


def ratio(n, d):
    return n / d if n is not None and d else None


def _digits(value):
    return max(0, 3 - int(math.floor(math.log10(abs(value))))) if value else 0


def pm(stat, expected_n=None):
    """Format mean ± SD with ~4 significant digits; mark reduced n."""
    mean, sd = stat.get("mean"), stat.get("sd")
    if mean is None:
        return "n/a (n=0)"
    d = _digits(mean)
    text = f"{mean:.{d}f}" if sd is None else f"{mean:.{d}f} ± {sd:.{d}f}"
    if expected_n is not None and stat.get("n") != expected_n:
        text += f" (n={stat.get('n')})"
    return text


def ci_text(stat):
    """Format the Student-t 95% CI, or say why it is not available."""
    if stat.get("ci95_low") is None:
        return "n/a"
    d = _digits(stat["mean"])
    return f"[{stat['ci95_low']:.{d}f}, {stat['ci95_high']:.{d}f}]"


def write_text(path, text):
    with open(path, "x") as f:
        f.write(text)


def write_csv(path, rows):
    keys = []
    for row in rows:
        keys += [k for k in row if k not in keys]
    with open(path, "x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    k: json.dumps(v) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                }
            )


def fingerprint(root):
    files = {}
    for path in sorted(root.rglob("*")):
        rel = str(path.relative_to(root))
        if path.is_symlink():
            files[rel] = {"symlink": os.readlink(path)}
        elif path.is_file():
            st = path.stat()
            files[rel] = {
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": sha256_file(path),
            }
    return files


# --------------------------------------------------------------------------
# 1–2. Arrival accuracy and dispatch timing
# --------------------------------------------------------------------------


def peak_rate(times, window=1.0):
    times = sorted(times)
    best = 0
    for i, t in enumerate(times):
        best = max(best, bisect.bisect_right(times, t + window) - i)
    return best / window


def rate(times):
    times = sorted(times)
    return (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else None


def arrival_timing(results, cond):
    lag = [r["actual_arrival"] - r["expected_arrival"] for r in results]
    send = [
        r["request_sent"] - r["actual_arrival"]
        for r in results
        if r.get("request_sent") is not None
    ]
    total = [
        r["request_sent"] - r["expected_arrival"]
        for r in results
        if r.get("request_sent") is not None
    ]
    expected = [r["expected_arrival"] for r in results]
    actual = [r["actual_arrival"] for r in results]
    sent = [r["request_sent"] for r in results if r.get("request_sent") is not None]
    trace_qps, dispatch_qps = rate(expected), rate(actual)
    row = {
        "arrival_error_s": dist(lag),
        "send_lag_s": dist(send),
        "sent_minus_expected_s": dist(total),
        "requests_with_request_sent": len(send),
        "trace_qps": trace_qps,
        "dispatch_qps": dispatch_qps,
        "send_qps": rate(sent),
        "offered_qps": cond["offered_qps"],
        "dispatch_over_trace": ratio(dispatch_qps, trace_qps),
        "dispatch_over_offered": ratio(dispatch_qps, cond["offered_qps"]),
        "peak_1s_trace_rate": peak_rate(expected),
        "peak_1s_dispatch_rate": peak_rate(actual),
        "first_dispatch_s": min(actual, default=None),
        "last_dispatch_minus_last_expected_s": max(actual) - max(expected)
        if actual
        else None,
        # Results are in trace (dispatch) order.
        "order_inversions": sum(
            b["actual_arrival"] < a["actual_arrival"]
            for a, b in zip(results, results[1:])
        ),
    }
    for t in LATE_THRESHOLDS_S:
        row[f"late_gt_{t:g}s"] = sum(x > t for x in lag)
    known = [
        x
        for x in (row["arrival_error_s"]["p99"], row["send_lag_s"]["p99"])
        if x is not None
    ]
    # True if any known lag exceeds the limit, False only when both are known.
    if any(x > CLIENT_LAG_LIMIT_S for x in known):
        row["client_limited"] = True
    else:
        row["client_limited"] = False if len(known) == 2 else None
    return row


def completion_profile(results):
    ok = sorted((r for r in results if r["success"]), key=lambda r: r["actual_arrival"])
    if not ok:
        return {}
    done = [r["actual_arrival"] + r["jct"] for r in ok]
    last_dispatch = max(r["actual_arrival"] for r in results)
    k = max(1, len(ok) // 10)
    first = statistics.mean(r["ttft"] for r in ok[:k])
    last = statistics.mean(r["ttft"] for r in ok[-k:])
    return {
        "drain_s": max(done) - last_dispatch,
        "ttft_first_decile_ms": first * 1000,
        "ttft_last_decile_ms": last * 1000,
        "ttft_growth": ratio(last, first),
        "completed_by_last_dispatch": sum(d <= last_dispatch for d in done),
    }


# --------------------------------------------------------------------------
# 3. Environment and configuration
# --------------------------------------------------------------------------


def parse_smi_q(text):
    """Parse `nvidia-smi -q` into ({path: value}, {bus_id: {path: value}})."""
    top, gpus, cur, stack = {}, {}, None, []
    for raw in (text or "").splitlines():
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith("="):
            continue
        indent = len(line) - len(line.lstrip())
        body = line.strip()
        if indent == 0 and re.fullmatch(r"GPU [0-9A-Fa-f]+:[0-9A-Fa-f:.]+", body):
            cur, stack = gpus.setdefault(body[4:], {}), []
            continue
        while stack and stack[-1][0] >= indent:
            stack.pop()
        match = re.match(r"(.+?)\s+:\s?(.*)$", body)
        target = top if cur is None else cur
        if match:
            path = "/".join([s for _, s in stack] + [match.group(1).strip()])
            target.setdefault(path, match.group(2).strip())
        else:
            stack.append((indent, body))
    return top, gpus


def pick(fields, *suffixes):
    for suffix in suffixes:
        for key, value in fields.items():
            if key == suffix or key.endswith("/" + suffix):
                return value
    return None


def gpu_identity(job_dir, uuid):
    top, gpus = parse_smi_q(read(job_dir / "gpu-info.txt"))
    fields = next((g for g in gpus.values() if pick(g, "GPU UUID") == uuid), {})
    return {
        "name": pick(fields, "Product Name"),
        "architecture": pick(fields, "Product Architecture"),
        "vbios": pick(fields, "VBIOS Version"),
        "memory_total": pick(fields, "FB Memory Usage/Total"),
        "max_sm_clock": pick(fields, "Max Clocks/SM"),
        "power_limit": pick(
            fields, "Current Power Limit", "Enforced Power Limit", "Power Limit"
        ),
        "persistence_mode": pick(fields, "Persistence Mode"),
        "mig_mode": pick(fields, "MIG Mode/Current"),
        "ecc_mode": pick(fields, "ECC Mode/Current"),
        "pcie_gen_max": pick(
            fields, "PCIe Generation/Max", "PCIe Generation/Device Max"
        ),
        "pcie_width_max": pick(fields, "Link Width/Max"),
        "driver": pick(top, "Driver Version"),
        "cuda": pick(top, "CUDA Version"),
    }


def gpu_link(job_dir, uuid_a, uuid_b):
    """nvidia-smi topo -m connection type between two GPUs, e.g. NV12 or SYS."""
    index = {}
    inv = job_dir / "gpu-inventory.csv"
    if inv.exists():
        for row in csv.DictReader(io.StringIO(inv.read_text()), skipinitialspace=True):
            index[row.get("uuid", "").strip()] = row.get("index", "").strip()
    a, b = index.get(uuid_a), index.get(uuid_b)
    lines = [
        ANSI.sub("", x).split()
        for x in (read(job_dir / "gpu-topology.txt") or "").splitlines()
    ]
    header = next((x for x in lines if x and x[0] == "GPU0"), None)
    rows = {
        x[0]: x
        for x in lines
        if x and re.fullmatch(r"GPU\d+", x[0]) and x is not header
    }
    try:
        return rows[f"GPU{a}"][1 + header.index(f"GPU{b}")]
    except (KeyError, ValueError, IndexError, TypeError, AttributeError):
        return None


def packages(path):
    found = {}
    for line in (read(path) or "").splitlines():
        name, sep, version = line.partition("==")
        if not sep:
            name, sep, version = line.partition(" @ ")
        if sep:
            found[name.strip().lower().replace("_", "-")] = version.strip()
    return {k: found.get(k) for k in KEY_PACKAGES}


def model_snapshot(model_path, inspect_local):
    """Identity of the Hugging Face snapshot, from its path and blob links.

    Weights are never read: each file in a snapshot is a link to a blob whose
    name is the file's hash (SHA-256 for LFS files).
    """
    info = {
        "path": model_path,
        "snapshot_revision": Path(model_path).name if model_path else None,
        "inspected": False,
    }
    path = Path(model_path) if model_path else None
    if not inspect_local or path is None or not path.is_dir():
        return info
    blobs, skipped = {}, []
    for f in sorted(path.rglob("*")):
        rel = str(f.relative_to(path))
        if f.is_symlink():
            blobs[rel] = Path(os.readlink(f)).name
        elif f.is_file() and f.stat().st_size < (64 << 20):
            blobs[rel] = "sha256:" + sha256_file(f)
        elif f.is_file():
            skipped.append(rel)
    info.update(
        inspected=True,
        files=blobs,
        large_files_not_hashed=skipped,
        fingerprint=hashlib.sha256(
            json.dumps(blobs, sort_keys=True).encode()
        ).hexdigest(),
    )
    return info


def git_clean(text):
    """`git status --porcelain` output: True if empty, False if it lists
    changes, None if the file was not recorded."""
    return None if text is None else not text.strip()


def checksums_ok(text):
    """True if every recorded checksum passed, None if none were recorded."""
    lines = [line for line in (text or "").splitlines() if line.strip()]
    return all(line.endswith(": OK") for line in lines) if lines else None


def job_environment(job_dir, inspect_model):
    cfg = config(job_dir / "config.env") if (job_dir / "config.env").exists() else {}
    host = {}
    for line in (read(job_dir / "host.txt") or "").splitlines():
        key, sep, value = line.partition("=")
        if sep:
            host[key] = value
    env = {
        "job_id": job_dir.name,
        "hostname": host.get("hostname"),
        "git_commit": (read(job_dir / "git-commit.txt") or "").strip() or None,
        "git_status_clean": git_clean(read(job_dir / "git-status.txt")),
        "vllm_version": (read(job_dir / "vllm-version.txt") or "").strip() or None,
        "vllm_environment_sha256": sha256_file(job_dir / "vllm-environment.txt")
        if (job_dir / "vllm-environment.txt").exists()
        else None,
        "workload_environment_sha256": sha256_file(job_dir / "workload-environment.txt")
        if (job_dir / "workload-environment.txt").exists()
        else None,
        "manifest_sha256": sha256_file(job_dir / "official-conditions.json")
        if (job_dir / "official-conditions.json").exists()
        else None,
        "code_sha256": sha256_file(job_dir / "code-sha256.json")
        if (job_dir / "code-sha256.json").exists()
        else None,
        "datasets_ok": checksums_ok(read(job_dir / "dataset-checksums.txt")),
        "nofile_soft_effective": host.get("nofile_soft_effective"),
        "prefill_decode_link": gpu_link(
            job_dir, cfg.get("PREFILL_GPU"), cfg.get("DECODE_GPU")
        ),
        "model": model_snapshot(cfg.get("MODEL"), inspect_model),
        "config": cfg,
    }
    env["packages_vllm_env"] = packages(job_dir / "vllm-environment.txt")
    env["packages_workload_env"] = packages(job_dir / "workload-environment.txt")
    for role in ROLES:
        env[f"{role}_gpu"] = gpu_identity(job_dir, cfg.get(f"{role.upper()}_GPU"))
    return env


def flatten(prefix, value, out):
    if isinstance(value, dict):
        for k, v in value.items():
            if k != "files":
                flatten(f"{prefix}.{k}" if prefix else k, v, out)
    else:
        out[prefix] = value
    return out


def consistency(envs_by_rep):
    """Field-by-field comparison of the jobs behind each repetition."""
    flat = {rep: flatten("", env, {}) for rep, env in envs_by_rep.items()}
    keys = sorted({k for f in flat.values() for k in f})
    rows = []
    for key in keys:
        values = {rep: f.get(key) for rep, f in flat.items()}
        distinct = {json.dumps(v, sort_keys=True) for v in values.values()}
        leaf = key.split(".")[-1]
        rows.append(
            {
                "field": key,
                "consistent": len(distinct) == 1,
                "expected_to_vary": leaf in PER_JOB_FIELDS,
                **values,
            }
        )
    return rows


def engine_identity(runtime):
    out = {}
    match = ENGINE.search(runtime)
    if match:
        out["engine_version"] = match.group(1)
        line = match.group(2)
        out["engine_config_sha256"] = hashlib.sha256(line.encode()).hexdigest()[:16]
        for field in ENGINE_FIELDS:
            m = re.search(rf"\b{field}=('[^']*'|[^,]*)", line)
            out[field] = m.group(1).strip("'") if m else None
    for key, pattern in WORKER_LOG.items():
        m = pattern.search(runtime)
        out[key] = m.group(1).replace(",", "") if m else None
    return out


# --------------------------------------------------------------------------
# 4. NIXL metric presence and 6. worker utilization
# --------------------------------------------------------------------------


def series_status(before, after, name):
    """Distinguish a missing metric from a genuine zero."""
    full = "vllm:" + name
    b = {k: v for k, v in before.items() if k[0] == full}
    a = {k: v for k, v in after.items() if k[0] == full}
    if not a and not b:
        return "missing", None
    if not b:
        return "missing_before", None
    if not a:
        return "missing_after", None
    if set(b) - set(a):
        return "series_disappeared", None
    change = [a[k] - b.get(k, 0.0) for k in a]
    if any(c < 0 for c in change):
        return "counter_reset", None
    value = sum(change)
    return ("zero" if value == 0 else "nonzero"), value


def parse_started(path):
    try:
        return datetime.fromisoformat((read(path) or "").strip())
    except ValueError:
        return None


def log_time(match, started):
    month, day, hh, mm, ss = map(int, match.groups())
    year = started.year + (1 if month < started.month else 0)
    return datetime(year, month, day, hh, mm, ss, tzinfo=started.tzinfo).timestamp()


def scheduler_samples(runtime, start_unix, end_unix, started):
    """Scheduler stats lines logged during the benchmark (plus one interval).

    Falls back to the whole runtime log when lines carry no timestamp.
    """
    lines = [x for x in runtime.splitlines() if LOG.search(x)]
    timed = (
        started is not None
        and start_unix is not None
        and any(LOG_TIME.search(x) for x in lines)
    )
    rows = []
    for line in lines:
        m = LOG.search(line)
        if timed:
            t = LOG_TIME.search(line)
            if t is None:
                continue
            ts = log_time(t, started)
            if not start_unix <= ts <= end_unix + STATS_INTERVAL_S + 1:
                continue
        thr = THROUGHPUT.search(line)
        fetch = FETCH.search(line)
        pre = PREEMPT.search(line)
        hit = PREFIX_RATE.search(line)
        rows.append(
            {
                "running": float(m.group(1)),
                "waiting": float(m.group(2)),
                "kv_pct": float(m.group(3)),
                "prompt_tps": float(thr.group(1)) if thr else None,
                "gen_tps": float(thr.group(2)) if thr else None,
                "kv_fetch_waiting": float(fetch.group(1)) if fetch else 0.0,
                "preempt_logged": float(pre.group(1)) if pre else 0.0,
                "prefix_hit_pct": float(hit.group(1)) if hit else None,
            }
        )
    return rows, ("benchmark-window" if timed else "whole-runtime")


def gpu_sample_stats(path):
    by_uuid = {}
    if not path.exists():
        return by_uuid
    with path.open(newline="") as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) != 4 or row[0].startswith("timestamp"):
                continue
            try:
                mem, util = float(row[2].split()[0]), float(row[3].split()[0])
            except (ValueError, IndexError):
                continue
            by_uuid.setdefault(row[1].strip(), []).append((mem, util))
    return {
        uuid: {
            "samples": len(v),
            "util": dist([x[1] for x in v]),
            "busy_fraction": sum(x[1] > 0 for x in v) / len(v),
            "memory_max_mib": max(x[0] for x in v),
        }
        for uuid, v in by_uuid.items()
    }


def gpu_state(path):
    out = {}
    if not path.exists():
        return out
    for row in csv.DictReader(io.StringIO(path.read_text()), skipinitialspace=True):
        clean = {k.split(" [")[0].strip(): (v or "").strip() for k, v in row.items()}
        out[clean.get("uuid")] = {
            "temperature_c": _num(clean.get("temperature.gpu")),
            "sm_clock_mhz": _num(clean.get("clocks.sm")),
        }
    return out


def _num(text):
    try:
        return float(str(text).split()[0])
    except (ValueError, IndexError):
        return None


def worker_analysis(attempt, role, cfg, data, offsets, sel_worker):
    before_path = attempt / f"{role}-metrics-before.txt"
    after_path = attempt / f"{role}-metrics-after.txt"
    before = metrics(before_path) if before_path.exists() else {}
    after = metrics(after_path) if after_path.exists() else {}
    runtime, _, window = split_log(attempt / f"{role}.log", offsets)
    started = parse_started(attempt / "started-at.txt")
    samples, sample_window = scheduler_samples(
        runtime, data.get("start_unix"), data.get("end_unix"), started
    )
    raw_limit = cfg.get(f"{role.upper()}_MAX_NUM_SEQS")
    limit = int(raw_limit) if raw_limit else None

    def hist_mean(name):
        return ratio(
            delta(before, after, name + "_sum"), delta(before, after, name + "_count")
        )

    def col(key):
        return [s[key] for s in samples if s[key] is not None]

    nixl = {}
    for key, name in NIXL_SERIES.items():
        status, value = series_status(before, after, name)
        nixl[key] = {"status": status, "value": value}

    uuid = cfg.get(f"{role.upper()}_GPU")
    gpu = gpu_sample_stats(attempt / "gpu-samples.csv").get(uuid, {})
    state = gpu_state(attempt / "gpu-state-before-benchmark.csv").get(uuid, {})
    w = sel_worker or {}
    return {
        "log_window": window,
        "stats_sample_window": sample_window,
        "stats_samples": len(samples),
        "running_mean": dist(col("running"))["mean"],
        "running_max": dist(col("running"))["max"],
        "waiting_mean": dist(col("waiting"))["mean"],
        "waiting_max": dist(col("waiting"))["max"],
        "samples_waiting": sum(s["waiting"] > 0 for s in samples) if samples else None,
        "samples_at_seq_limit": sum(s["running"] >= limit for s in samples)
        if samples and limit
        else None,
        "kv_usage_mean_pct": dist(col("kv_pct"))["mean"],
        "kv_usage_max_pct": dist(col("kv_pct"))["max"],
        "kv_fetch_waiting_max": dist(col("kv_fetch_waiting"))["max"],
        "prompt_tps_mean": dist(col("prompt_tps"))["mean"],
        "gen_tps_mean": dist(col("gen_tps"))["mean"],
        "prefix_hit_logged_mean_pct": dist(col("prefix_hit_pct"))["mean"],
        "kv_capacity_tokens": (kv_capacity(before_path) or {}).get("kv_tokens"),
        "kv_cache_max_concurrency": (kv_capacity(before_path) or {}).get(
            "kv_cache_max_concurrency"
        ),
        "preemptions": delta(before, after, "num_preemptions_total"),
        "local_prefix_hit_ratio": w.get("local_prefix_hit_ratio"),
        "external_prefix_hit_ratio": w.get("external_prefix_hit_ratio"),
        "prompt_tokens": delta(before, after, "prompt_tokens_total"),
        "prompt_tokens_cached": delta(before, after, "prompt_tokens_cached_total"),
        "cached_token_ratio": ratio(
            delta(before, after, "prompt_tokens_cached_total"),
            delta(before, after, "prompt_tokens_total"),
        ),
        "requests_finished": delta(before, after, "request_success_total"),
        **{f"{h}_mean_s": hist_mean(h) for h in HISTOGRAMS},
        "histogram_counts": {h: delta(before, after, h + "_count") for h in HISTOGRAMS},
        "nixl_bytes_per_transfer": ratio(
            nixl["bytes_transferred"]["value"], nixl["transfers"]["value"]
        ),
        "gpu_samples": gpu.get("samples"),
        "gpu_util_mean_pct": (gpu.get("util") or {}).get("mean"),
        "gpu_util_p50_pct": (gpu.get("util") or {}).get("p50"),
        "gpu_util_p95_pct": (gpu.get("util") or {}).get("p95"),
        "gpu_busy_fraction": gpu.get("busy_fraction"),
        "gpu_memory_max_mib": gpu.get("memory_max_mib"),
        "gpu_temp_before_c": state.get("temperature_c"),
        "gpu_sm_clock_before_mhz": state.get("sm_clock_mhz"),
        "nixl": nixl,
        "identity": engine_identity(runtime),
    }


# --------------------------------------------------------------------------
# Per run
# --------------------------------------------------------------------------


def analyze_run(sel, cond, manifest):
    attempt = Path(sel["path"])
    data = json.loads((attempt / "result.json").read_text())
    results = data["results"]
    ok = [r for r in results if r["success"]]
    cfg = config(attempt / "config.env") if (attempt / "config.env").exists() else {}
    offsets_path = attempt / OFFSETS
    offsets = json.loads(offsets_path.read_text()) if offsets_path.exists() else {}
    rep = sel["repetition"]
    run = {
        "run_id": sel["run_id"],
        "condition": cond["id"],
        "workload": cond["workload"],
        "load_factor": cond["load_factor"],
        "load_label": cond["load_label"],
        "repetition": rep,
        "attempt": sel["attempt"],
        "job_id": sel.get("job_id"),
        "position_in_job": manifest["run_order"][rep]["conditions"].index(cond["id"])
        + 1,
        "started_at": (read(attempt / "started-at.txt") or "").strip() or None,
        "flags": sel.get("flags", []),
        "requests": len(results),
        "successful": len(ok),
        "failed": len(results) - len(ok),
        "duration_s": data["duration"],
        "trace_realized_qps": cond["trace_realized_qps"],
        "achieved_throughput_req_s": sel["achieved_throughput_req_s"],
        "input_token_throughput": sel["input_token_throughput"],
        "output_token_throughput": sel["output_token_throughput"],
        "timing": arrival_timing(results, cond),
        "completion": completion_profile(results),
        "latency_ms": {
            m: dist([r.get(m) for r in ok], 1000) for m in ("ttft", "tpot", "jct")
        },
        "workers": {
            role: worker_analysis(
                attempt, role, cfg, data, offsets, (sel.get("workers") or {}).get(role)
            )
            for role in ROLES
        },
    }
    run["throughput_over_dispatch"] = ratio(
        run["achieved_throughput_req_s"], run["timing"]["dispatch_qps"]
    )
    run["ttft_breakdown"] = ttft_breakdown(run)
    return (
        run,
        [r.get("ttft") for r in ok],
        [r.get("tpot") for r in ok],
        [r.get("jct") for r in ok],
    )


def to_ms(seconds):
    return seconds * 1000 if seconds is not None else None


# Inconsistencies that make a run's decomposition unusable for labels.
BLOCKING = {
    "negative_residual",
    "prefill_queue_plus_compute_exceeds_e2e",
    "request_populations_differ",
}


def ttft_breakdown(run):
    """Approximate decomposition of mean client TTFT (a derived estimate).

    Measured inputs are the client TTFT mean (successful requests) and worker
    histogram means (every request a worker saw between the two metric
    snapshots). Derived values are differences of those means:

      prefill_other         = prefill e2e - prefill queue - prefill compute
      unattributed_residual = client TTFT - prefill e2e - decode TTFT

    The residual mixes proxy and HTTP time, tokenization, differences in
    clock origin and in request populations. It is not a measurement of proxy
    overhead, may be negative, and is kept as computed. A largest component
    is named only when the decomposition is complete and free of BLOCKING
    inconsistencies.
    """
    p, d = run["workers"]["prefill"], run["workers"]["decode"]
    measured = {
        "client_ttft": run["latency_ms"]["ttft"]["mean"],
        "prefill_e2e": to_ms(p["e2e_request_latency_seconds_mean_s"]),
        "prefill_queue": to_ms(p["request_queue_time_seconds_mean_s"]),
        "prefill_compute": to_ms(p["request_prefill_time_seconds_mean_s"]),
        "decode_ttft": to_ms(d["time_to_first_token_seconds_mean_s"]),
        "decode_queue": to_ms(d["request_queue_time_seconds_mean_s"]),
        "kv_transfer_per_transfer": to_ms(d["nixl_xfer_time_seconds_mean_s"]),
    }
    out = {
        "kind": "derived estimate from measured means; approximate",
        "measured_ms": measured,
        "missing_measurements": sorted(k for k, v in measured.items() if v is None),
    }
    client, p_e2e, d_ttft = (
        measured["client_ttft"],
        measured["prefill_e2e"],
        measured["decode_ttft"],
    )
    if None in (client, p_e2e, d_ttft):
        return out | {"available": False, "complete": False, "inconsistencies": []}
    q, c = measured["prefill_queue"], measured["prefill_compute"]
    derived = {
        "prefill_other": p_e2e - q - c if None not in (q, c) else None,
        "unattributed_residual": client - p_e2e - d_ttft,
    }
    components = {
        "prefill_queue": q,
        "prefill_compute": c,
        "prefill_other": derived["prefill_other"],
        "decode_first_token": d_ttft,
        "unattributed_residual": derived["unattributed_residual"],
    }
    complete = all(v is not None for v in components.values())
    issues = []
    if derived["unattributed_residual"] < 0:
        issues.append("negative_residual")
    if derived["prefill_other"] is not None and derived["prefill_other"] < 0:
        issues.append("prefill_queue_plus_compute_exceeds_e2e")
    if client and abs(derived["unattributed_residual"]) > 0.5 * client:
        issues.append("residual_exceeds_half_of_client_ttft")
    counts = {
        "client_successful": run["latency_ms"]["ttft"]["n"],
        "prefill_e2e": (p.get("histogram_counts") or {}).get(
            "e2e_request_latency_seconds"
        ),
        "decode_ttft": (d.get("histogram_counts") or {}).get(
            "time_to_first_token_seconds"
        ),
    }
    if None in counts.values():
        issues.append("request_populations_unverified")
    elif len(set(counts.values())) > 1:
        issues.append("request_populations_differ")
    usable = complete and not set(issues) & BLOCKING
    return out | {
        "available": True,
        "complete": complete,
        "usable_for_attribution": usable,
        "derived_ms": derived,
        "populations": counts,
        # Shares sum to 1 by construction when complete.
        "share": {k: v / client for k, v in components.items() if v is not None}
        if client
        else {},
        "largest_component": max(components, key=components.get) if usable else None,
        "inconsistencies": issues,
    }


# --------------------------------------------------------------------------
# 5, 7, 8. Across repetitions
# --------------------------------------------------------------------------

LATENCY_STATS = ("mean", "p50", "p95", "p99")


def latency_metric(metric, stat):
    return lambda r: r["latency_ms"][metric][stat]


SUMMARY_METRICS = {
    **{
        f"{m}_{stat}_ms": latency_metric(m, stat)
        for m in ("ttft", "tpot", "jct")
        for stat in LATENCY_STATS
    },
    "throughput_req_s": lambda r: r["achieved_throughput_req_s"],
    "input_tok_s": lambda r: r["input_token_throughput"],
    "output_tok_s": lambda r: r["output_token_throughput"],
    "dispatch_qps": lambda r: r["timing"]["dispatch_qps"],
    "arrival_error_p99_ms": lambda r: to_ms(r["timing"]["arrival_error_s"]["p99"]),
    "send_lag_p99_ms": lambda r: to_ms(r["timing"]["send_lag_s"]["p99"]),
    "drain_s": lambda r: r["completion"].get("drain_s"),
}
# Presentation priority: TTFT and TPOT are the primary metrics, JCT and
# throughput secondary, dispatch timing validates the load, and worker
# resource measurements are diagnostic only.
PRIMARY_METRICS = ("ttft", "tpot")
SECONDARY_METRICS = ("jct",)


def metric_class(name):
    head = name.split("_")[0]
    if head in PRIMARY_METRICS:
        return "primary"
    if head in SECONDARY_METRICS or name in (
        "throughput_req_s",
        "input_tok_s",
        "output_tok_s",
    ):
        return "secondary"
    if name in ("dispatch_qps", "arrival_error_p99_ms", "send_lag_p99_ms", "drain_s"):
        return "load validation"
    return "diagnostic"


WORKER_METRICS = (
    "gpu_util_mean_pct",
    "gpu_busy_fraction",
    "kv_usage_mean_pct",
    "kv_usage_max_pct",
    "running_mean",
    "waiting_mean",
    "waiting_max",
    "samples_at_seq_limit",
    "preemptions",
    "local_prefix_hit_ratio",
    "cached_token_ratio",
    "request_queue_time_seconds_mean_s",
    "request_prefill_time_seconds_mean_s",
    "nixl_xfer_time_seconds_mean_s",
)


def data_status(valid, expected):
    if valid == 0:
        return "no valid runs"
    if valid < expected:
        return f"incomplete ({valid}/{expected} runs)"
    return "complete"


def condition_tables(runs, pooled, manifest, cv_limit):
    conditions, variability = [], []
    for cond in manifest["conditions"]:
        reps = sorted(
            (r for r in runs if r["condition"] == cond["id"]),
            key=lambda r: r["repetition"],
        )
        entry = {
            "condition": cond["id"],
            "workload": cond["workload"],
            "load_label": cond["load_label"],
            "load_factor": cond["load_factor"],
            "offered_qps": cond["offered_qps"],
            "trace_realized_qps": cond["trace_realized_qps"],
            "repetitions": [r["repetition"] for r in reps],
            "runs_valid": len(reps),
            "runs_expected": len(manifest["repetitions"]),
            "data_status": data_status(len(reps), len(manifest["repetitions"])),
            "requests_per_run": cond["requests"],
            "completion_rate": ratio(
                sum(r["successful"] for r in reps), sum(r["requests"] for r in reps)
            ),
        }
        for name, fn in SUMMARY_METRICS.items():
            entry[name] = across([fn(r) for r in reps])
        for role in ROLES:
            for m in WORKER_METRICS:
                entry[f"{role}_{m}"] = across([r["workers"][role][m] for r in reps])
        entry["pooled_ms"] = {
            m: dist([x for r in reps for x in pooled[r["run_id"]][m]], 1000)
            for m in ("ttft", "tpot", "jct")
        }
        entry["bottleneck"] = bottleneck(reps, entry)
        conditions.append(entry)
        for name in SUMMARY_METRICS:
            s = entry[name]
            variability.append(
                {
                    "condition": cond["id"],
                    "metric": name,
                    "metric_class": metric_class(name),
                    "n": s["n"],
                    "n_missing": s["n_missing"],
                    "mean": s["mean"],
                    "sd": s["sd"],
                    "cv": s["cv"],
                    "range_rel": s["range_rel"],
                    "t_crit": s["t_crit"],
                    "ci95_half": s["ci95_half"],
                    "ci95_low": s["ci95_low"],
                    "ci95_high": s["ci95_high"],
                    "ci95_note": s["ci95_note"],
                    "high_variability": s["cv"] is not None and s["cv"] > cv_limit,
                    **{r["repetition"]: SUMMARY_METRICS[name](r) for r in reps},
                }
            )
    return conditions, variability


def tri(values):
    """Combine per-run booleans: True if any is True, False only if all are
    known and False, otherwise None (unknown)."""
    if any(v is True for v in values):
        return True
    return False if values and all(v is False for v in values) else None


def bottleneck(reps, entry):
    """Indicative bottleneck label with its evidence (heuristic, not causal).

    Missing evidence is never read as the absence of a problem: a criterion
    that cannot be evaluated is reported as missing and the label says so.
    """
    note = "indicative heuristic; not a causal finding"

    def stat(fn):
        a = across([fn(r) for r in reps])
        return {"mean": a["mean"], "n": a["n"], "of": len(reps)}

    # Only complete, internally consistent decompositions name a component.
    usable = [r for r in reps if r["ttft_breakdown"].get("usable_for_attribution")]
    keys = {k for r in usable for k in r["ttft_breakdown"]["share"]}
    share = {
        k: statistics.mean(r["ttft_breakdown"]["share"][k] for r in usable)
        for k in keys
    }
    largest = max(share, key=share.get) if share else None
    evidence = {
        "ttft_share_approx": share,
        "ttft_breakdown_usable_runs": len(usable),
        "ttft_breakdown_runs": len(reps),
        "throughput_over_dispatch": stat(lambda r: r["throughput_over_dispatch"]),
        "ttft_growth": stat(lambda r: r["completion"].get("ttft_growth")),
        "drain_s": stat(lambda r: r["completion"].get("drain_s")),
    }
    for role in ROLES:
        for key in (
            "gpu_util_mean_pct",
            "waiting_max",
            "samples_at_seq_limit",
            "kv_usage_max_pct",
            "preemptions",
        ):
            evidence[f"{role}_{key}"] = stat(
                lambda r, role=role, key=key: r["workers"][role][key]
            )

    def per_run(test):
        return tri([test(r) for r in reps])

    def above(value, limit):
        return None if value is None else value > limit

    client_limited = tri([r["timing"]["client_limited"] for r in reps])
    preemptions = per_run(
        lambda r: tri([above(r["workers"][role]["preemptions"], 0) for role in ROLES])
    )
    overloaded = per_run(
        lambda r: tri(
            [
                None
                if r["throughput_over_dispatch"] is None
                else r["throughput_over_dispatch"] < 0.95,
                above(r["completion"].get("ttft_growth"), 2),
            ]
        )
    )
    queueing = per_run(
        lambda r: tri(
            [
                above(r["workers"]["prefill"]["waiting_max"], 0),
                above(r["ttft_breakdown"].get("share", {}).get("prefill_queue"), 0.25)
                if r["ttft_breakdown"].get("complete")
                else None,
            ]
        )
    )
    criteria = {
        "client_limited": client_limited,
        "preemptions": preemptions,
        "overloaded": overloaded,
        "prefill_queueing": queueing,
    }
    missing = [k for k, v in criteria.items() if v is None]
    if largest is None:
        missing.append("ttft_breakdown")

    if not reps:
        missing.insert(0, "runs")
        label = "no valid runs; nothing can be evaluated"
    elif client_limited:
        label = "benchmark client dispatch limited"
    elif preemptions:
        label = "KV cache pressure indicated (preemptions observed)"
    elif overloaded and queueing:
        label = "prefill capacity indicated (overloaded, prefill queueing)"
    elif missing:
        label = "insufficient data (missing: " + ", ".join(missing) + ")"
        if overloaded:
            label += "; overload indicated"
    elif largest == "unattributed_residual":
        label = (
            "overloaded" if overloaded else "not overloaded"
        ) + "; unattributed residual largest (inconclusive)"
    elif overloaded:
        label = f"overloaded; largest approximate TTFT component: {largest}"
    elif largest == "prefill_queue":
        label = "prefill queueing indicated (not overloaded)"
    else:
        label = f"not overloaded; largest approximate TTFT component: {largest}"
    if largest is not None and len(usable) < len(reps):
        label += f" (breakdown from {len(usable)}/{len(reps)} runs)"
    return {
        "label": label,
        "status": note,
        "criteria": criteria,
        "missing_evidence": missing,
        "overloaded": overloaded,
        "evidence": evidence,
    }


REP_EFFECT_METRICS = (
    "ttft_mean_ms",
    "ttft_p99_ms",
    "tpot_mean_ms",
    "tpot_p99_ms",
    "jct_mean_ms",
    "throughput_req_s",
)
REL_DEV = "_mean_rel_dev"
REP_EFFECT_LIMIT = 0.05


def repetition_effects(runs, conditions):
    """Mean of (run value / condition mean) per repetition and metric.

    `<metric>_mean_rel_dev` is the deviation; `<metric>_n` counts the runs
    it averages and is not a deviation.
    """
    means = {c["condition"]: c for c in conditions}
    rows = []
    for rep in sorted({r["repetition"] for r in runs}):
        row = {"repetition": rep}
        for name in REP_EFFECT_METRICS:
            rel = []
            for r in runs:
                m = means[r["condition"]][name]["mean"]
                v = SUMMARY_METRICS[name](r)
                if r["repetition"] == rep and m and v is not None:
                    rel.append(v / m - 1)
            row[f"{name}{REL_DEV}"] = statistics.mean(rel) if rel else None
            row[f"{name}_n"] = len(rel)
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# 10. Issues for the E1 comparison
# --------------------------------------------------------------------------


def systematic_deviations(row, limit=REP_EFFECT_LIMIT):
    """Relative deviations above the limit; observation counts are ignored."""
    return {
        k: v
        for k, v in row.items()
        if k.endswith(REL_DEV) and v is not None and abs(v) > limit
    }


def issue(severity, area, finding, evidence=None, impact=""):
    return {
        "severity": severity,
        "area": area,
        "finding": finding,
        "evidence": evidence,
        "impact_on_e1_comparison": impact,
    }


def collect_issues(ctx):
    out = []
    s = ctx["official"]
    if not ctx["read_only_ok"]:
        out.append(
            issue(
                "critical",
                "provenance",
                "Campaign files changed during the analysis",
                ctx["changed_files"][:20],
                "Raw results may have been modified; rerun from a pristine copy.",
            )
        )
    if not s["complete"]:
        out.append(
            issue("critical", "completeness", "Campaign incomplete", s["missing_runs"])
        )
    if s["runs_with_request_failures"]:
        out.append(
            issue(
                "major",
                "request success",
                "Selected runs with request failures",
                s["runs_with_request_failures"],
                "Latency is over successful requests only; compare completion too.",
            )
        )
    if ctx["frozen_grid_mismatch"]:
        out.append(
            issue(
                "critical",
                "frozen conditions",
                "Manifest QPS differs from the frozen grid",
                ctx["frozen_grid_mismatch"],
                "E1 must use exactly the B0 offered QPS.",
            )
        )
    if ctx["manifest_copy_mismatch"]:
        out.append(
            issue(
                "critical",
                "frozen conditions",
                "A job's manifest copy differs from the analyzed manifest",
                ctx["manifest_copy_mismatch"],
            )
        )
    extra = [
        a["attempt"]
        for r in s["runs"]
        for a in r["attempts"]
        if a["status"] != "selected"
    ]
    if extra:
        out.append(
            issue(
                "info",
                "attempts",
                "Non-selected attempts exist (first-valid rule applied)",
                extra,
            )
        )
    for row in ctx["environment"]:
        if not row["consistent"] and not row["expected_to_vary"]:
            leaf = row["field"].split(".")[-1]
            out.append(
                issue(
                    "minor" if leaf in MINOR_ENV_FIELDS else "major",
                    "environment",
                    f"{row['field']} differs between repetitions",
                    {k: v for k, v in row.items() if k.startswith("rep")},
                    "Repetitions did not run in an identical environment; E1 must "
                    "match whichever value it is compared against.",
                )
            )
    hosts = {e.get("hostname") for e in ctx["envs"].values()}
    if len(hosts) > 1:
        out.append(
            issue(
                "minor",
                "environment",
                "Repetitions ran on different nodes",
                sorted(h or "?" for h in hosts),
                "Node-to-node variance is part of B0's SD; record E1's nodes and "
                "check the GPU model, driver and GPU-pair link match.",
            )
        )
    for role in ROLES:
        for key in ("engine_config_sha256", "kv_cache_tokens", "attention_backend"):
            values = {r["workers"][role]["identity"].get(key) for r in ctx["runs"]}
            if len(values) > 1:
                out.append(
                    issue(
                        "major",
                        "runtime configuration",
                        f"{role} {key} differs across runs",
                        sorted(map(str, values)),
                    )
                )
    for name, rows in ctx["nixl_by_status"].items():
        out.append(
            issue(
                "major",
                "NIXL metrics",
                f"NIXL metric not recorded ({name})",
                rows[:20],
                "Missing is not zero: failure counts for these runs are unknown. "
                "analyze_official treats missing as zero in failure classes.",
            )
        )
    no_xfer = [
        r["run_id"]
        for r in ctx["runs"]
        if r["workers"]["decode"]["nixl"]["transfers"]["status"] == "zero"
    ]
    if no_xfer:
        out.append(
            issue(
                "major",
                "NIXL metrics",
                "Decode recorded zero NIXL transfers",
                no_xfer,
                "KV transfer behaviour cannot be compared for these runs.",
            )
        )
    unknown = [
        r["run_id"] for r in ctx["runs"] if r["timing"]["client_limited"] is None
    ]
    if unknown:
        out.append(
            issue(
                "major",
                "dispatch",
                "Client-limited status unknown (dispatch timing missing)",
                unknown,
                "Delivery of the offered load cannot be confirmed for these runs.",
            )
        )
    short = [
        (c["condition"], c["data_status"])
        for c in ctx["conditions"]
        if c["data_status"] != "complete"
    ]
    if short:
        out.append(
            issue(
                "critical",
                "completeness",
                "Conditions without the expected number of valid runs",
                short,
                "Their statistics are unavailable or rest on fewer repetitions; "
                "they are not comparable with E1 until the runs are complete.",
            )
        )
    reduced = [
        (c["condition"], name, c[name]["n"], len(c["repetitions"]))
        for c in ctx["conditions"]
        for name in SUMMARY_METRICS
        if c[name]["n"] < len(c["repetitions"])
    ]
    if reduced:
        out.append(
            issue(
                "major",
                "missing data",
                "Aggregates computed from fewer observations than repetitions",
                reduced[:40],
                "Means, SDs and CIs for these use only the available runs.",
            )
        )
    flagged = {}
    for r in ctx["runs"]:
        for flag in r["ttft_breakdown"].get("inconsistencies", []):
            flagged.setdefault(flag, []).append(r["run_id"])
    for flag, ids in sorted(flagged.items()):
        out.append(
            issue(
                "minor",
                "TTFT decomposition",
                f"Decomposition inconsistency: {flag}",
                ids,
                "The decomposition is an approximate difference of means; do not "
                "read the residual as proxy overhead.",
            )
        )
    insufficient = [
        (c["condition"], c["bottleneck"]["missing_evidence"])
        for c in ctx["conditions"]
        if c["bottleneck"].get("missing_evidence")
    ]
    if insufficient:
        out.append(
            issue(
                "minor",
                "bottleneck",
                "Bottleneck criteria not evaluable for some conditions",
                insufficient,
                "Labels for these conditions are incomplete.",
            )
        )
    limited = [
        r["run_id"] for r in ctx["runs"] if r["timing"]["client_limited"] is True
    ]
    if limited:
        out.append(
            issue(
                "major",
                "dispatch",
                "Client-limited runs (P99 arrival error or send lag > 1 s)",
                limited,
                "Offered load was not delivered as specified.",
            )
        )
    known = [
        r for r in ctx["runs"] if r["timing"]["arrival_error_s"]["max"] is not None
    ]
    worst = max(
        known, key=lambda r: r["timing"]["arrival_error_s"]["max"], default=None
    )
    if worst and worst["timing"]["arrival_error_s"]["max"] > 0.1:
        out.append(
            issue(
                "minor",
                "dispatch",
                "Some requests dispatched > 100 ms late",
                {
                    r["run_id"]: r["timing"]["late_gt_0.1s"]
                    for r in ctx["runs"]
                    if r["timing"]["late_gt_0.1s"]
                },
                "Check that E1 shows comparable dispatch accuracy.",
            )
        )
    for cls, severity in (("primary", "major"), ("secondary", "minor")):
        high = [
            (v["condition"], v["metric"], round(v["cv"], 3))
            for v in ctx["variability"]
            if v["high_variability"] and v["metric_class"] == cls
        ]
        if high:
            out.append(
                issue(
                    severity,
                    "variability",
                    f"{cls.capitalize()} metrics with CV > {ctx['cv_limit']:.0%} "
                    "across repetitions",
                    high,
                    "As a rough guideline, a B0–E1 difference smaller than about "
                    "2 SD at these conditions is unlikely to be resolvable with 3 "
                    "repetitions. This is not a formal significance test.",
                )
            )
    for row in ctx["rep_effects"]:
        devs = systematic_deviations(row)
        if devs:
            out.append(
                issue(
                    "minor",
                    "variability",
                    f"{row['repetition']} deviates systematically "
                    f"(> {REP_EFFECT_LIMIT:.0%})",
                    devs,
                    "A repetition-level (node or time) effect may contribute to "
                    "the SD; this is a descriptive screen, not a test.",
                )
            )
    clocks = [
        r["workers"][role]["gpu_sm_clock_before_mhz"]
        for r in ctx["runs"]
        for role in ROLES
    ]
    clocks = [c for c in clocks if c]
    if clocks and (max(clocks) - min(clocks)) / max(clocks) > 0.05:
        out.append(
            issue(
                "minor",
                "hardware state",
                "SM clock before the benchmark varies > 5% across runs",
                {"min_mhz": min(clocks), "max_mhz": max(clocks)},
                "Idle clock readings vary with power state; inspect if large.",
            )
        )
    out += [
        issue(
            "major",
            "design",
            "Compiled B0 versus eager E1",
            "B0 runs with torch.compile and CUDA graphs; E1 currently requires "
            "--enforce-eager (docs/official-b0.md §1)",
            "Differences conflate the optimization with compilation mode; an "
            "eager B0 control is needed for an attributable E1 effect.",
        ),
        issue(
            "minor",
            "design",
            "Load reference came from the upstream toy proxy",
            "Saturation calibration (26443289.pbs101) predates the keep-alive "
            "fix (docs/official-b0.md §10.4)",
            "Load labels are nominal; comparisons at equal absolute QPS are "
            "unaffected.",
        ),
        issue(
            "minor",
            "design",
            "WL1 trace-realized QPS is 0.66–0.92 of offered",
            "Per-user 0.1 s spacing (docs/official-b0.md §3.1)",
            "Report realized and dispatch QPS; identical traces keep B0 and E1 "
            "comparable.",
        ),
        issue(
            "info",
            "measurement",
            "Worker queue/KV occupancy comes from 10 s log samples",
            "VLLM_LOG_STATS_INTERVAL=10; short WL1 runs have few samples",
            "Peak occupancy can be missed; use as indicative only.",
        ),
        issue(
            "info",
            "measurement",
            "TPOT divides the first-to-last text-chunk span by 15 (16 tokens)",
            "Client-side chunk timestamps include proxy streaming; chunks with "
            "several tokens or empty text mean fewer than 15 intervals may be "
            "observed, and chunk counts are not recorded",
            "TPOT is a primary metric; its tail percentiles rest on few "
            "requests per run and vary more than its mean.",
        ),
        issue(
            "info",
            "measurement",
            "GPU utilization is nvidia-smi utilization.gpu",
            "Fraction of time any kernel ran, not SM occupancy",
            "Do not read it as compute saturation.",
        ),
    ]
    return out


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------


def latency_columns(f, c, metrics=("ttft", "tpot", "jct")):
    cols = {}
    for m in metrics:
        for stat in LATENCY_STATS:
            name = f"{m.upper()} {'mean' if stat == 'mean' else stat.upper()}"
            cols[f"{name} (ms)"] = f(f"{m}_{stat}_ms")
            cols[f"{name} 95% CI"] = ci_text(c[f"{m}_{stat}_ms"])
    return cols


ID_COLUMNS = ("Workload", "Load", "Offered QPS", "Realized QPS")
STATUS_COLUMNS = ("n (runs)", "Runs expected", "Data status")


def main_table(conditions):
    """Publication table: mean ± sample SD, Student-t 95% CI and n.

    Columns run from primary (TTFT, TPOT) to secondary (JCT, throughput) to
    load validation (dispatch QPS).
    """
    rows = []
    for c in conditions:
        n = c["runs_expected"]

        def f(name, n=n, c=c):
            return pm(c[name], n)

        rows.append(
            {
                "Workload": c["workload"].upper(),
                "Load": c["load_label"],
                "Offered QPS": f"{c['offered_qps']:.6g}",
                "Realized QPS": f"{c['trace_realized_qps']:.6g}",
                **latency_columns(f, c, PRIMARY_METRICS),
                **latency_columns(f, c, SECONDARY_METRICS),
                "Throughput (req/s)": f("throughput_req_s"),
                "Throughput 95% CI": ci_text(c["throughput_req_s"]),
                "Completion": f"{c['completion_rate']:.4f}"
                if c["completion_rate"] is not None
                else "n/a",
                "Dispatch QPS": f("dispatch_qps"),
                "n (runs)": c["runs_valid"],
                "Runs expected": n,
                "Data status": c["data_status"],
            }
        )
    return rows


def table_subset(table, prefixes):
    """Identity and status columns plus those starting with a prefix."""
    out = []
    for row in table:
        keep = {k: row[k] for k in ID_COLUMNS}
        keep |= {k: v for k, v in row.items() if k.startswith(prefixes)}
        keep |= {k: row[k] for k in STATUS_COLUMNS}
        out.append(keep)
    return out


DIAGNOSTIC_COLUMNS = (
    ("decode GPU util (%)", "decode_gpu_util_mean_pct"),
    ("prefill GPU util (%)", "prefill_gpu_util_mean_pct"),
    ("decode KV max (%)", "decode_kv_usage_max_pct"),
    ("prefill waiting max", "prefill_waiting_max"),
    ("decode waiting max", "decode_waiting_max"),
    ("preemptions (decode)", "decode_preemptions"),
    ("NIXL xfer mean (s)", "decode_nixl_xfer_time_seconds_mean_s"),
    ("prefix hit (prefill)", "prefill_local_prefix_hit_ratio"),
)


def diagnostic_table(conditions):
    """Worker resource measurements: diagnostic context, not outcomes."""
    rows = []
    for c in conditions:
        row = {
            "Workload": c["workload"].upper(),
            "Load": c["load_label"],
        }
        for title, key in DIAGNOSTIC_COLUMNS:
            row[title] = pm(c[key], c["runs_expected"])
        row["Data status"] = c["data_status"]
        rows.append(row)
    return rows


def md_table(rows):
    head = list(rows[0]) if rows else []
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows]
    return lines


def condition_rows(conditions):
    rows = []
    for c in conditions:
        row = {
            k: c[k]
            for k in (
                "condition",
                "workload",
                "load_label",
                "offered_qps",
                "trace_realized_qps",
                "requests_per_run",
                "completion_rate",
                "runs_valid",
                "runs_expected",
                "data_status",
            )
        }
        row["repetitions"] = ";".join(c["repetitions"])
        for key, value in c.items():
            if isinstance(value, dict) and "cv" in value:
                for stat in (
                    "n",
                    "n_missing",
                    "mean",
                    "sd",
                    "cv",
                    "t_crit",
                    "ci95_half",
                    "ci95_low",
                    "ci95_high",
                    "min",
                    "max",
                ):
                    row[f"{key}_{stat}"] = value[stat]
        for m, d in c["pooled_ms"].items():
            row[f"pooled_{m}_n"] = d["n"]
            for stat in ("p50", "p99", "max"):
                row[f"pooled_{m}_{stat}_ms"] = d[stat]
        row["bottleneck_indication"] = c["bottleneck"]["label"]
        row["bottleneck_status"] = c["bottleneck"]["status"]
        rows.append(row)
    return rows


def run_row(r):
    row = {
        k: r[k]
        for k in (
            "run_id",
            "condition",
            "repetition",
            "attempt",
            "job_id",
            "position_in_job",
            "started_at",
            "requests",
            "successful",
            "failed",
            "duration_s",
            "achieved_throughput_req_s",
            "input_token_throughput",
            "output_token_throughput",
            "throughput_over_dispatch",
        )
    }
    row["flags"] = ";".join(r["flags"])
    for m, d in r["latency_ms"].items():
        for stat in ("n", "mean", "p50", "p95", "p99", "max"):
            row[f"{m}_{stat}" + ("" if stat == "n" else "_ms")] = d[stat]
    row.update({f"completion_{k}": v for k, v in r["completion"].items()})
    row["dispatch_qps"] = r["timing"]["dispatch_qps"]
    row["arrival_error_p99_ms"] = to_ms(r["timing"]["arrival_error_s"]["p99"])
    b = r["ttft_breakdown"]
    row["ttft_breakdown_complete"] = b.get("complete")
    row["ttft_largest_component_approx"] = b.get("largest_component")
    row["ttft_unattributed_residual_ms"] = (b.get("derived_ms") or {}).get(
        "unattributed_residual"
    )
    row["ttft_breakdown_inconsistencies"] = ";".join(b.get("inconsistencies", []))
    return row


def timing_row(r):
    t = r["timing"]
    row = {
        "run_id": r["run_id"],
        "condition": r["condition"],
        "repetition": r["repetition"],
    }
    for key in ("arrival_error_s", "send_lag_s", "sent_minus_expected_s"):
        for stat in ("mean", "p50", "p95", "p99", "max", "min"):
            v = t[key][stat]
            row[f"{key[:-2]}_{stat}_ms"] = v * 1000 if v is not None else None
    for key, value in t.items():
        if not isinstance(value, dict):
            row[key] = value
    return row


def worker_rows(r):
    rows = []
    for role, w in r["workers"].items():
        row = {
            "run_id": r["run_id"],
            "condition": r["condition"],
            "repetition": r["repetition"],
            "role": role,
        }
        row.update({k: v for k, v in w.items() if k not in ("nixl", "identity")})
        row.update({f"engine_{k}": v for k, v in w["identity"].items()})
        rows.append(row)
    return rows


def nixl_rows(r):
    return [
        {
            "run_id": r["run_id"],
            "condition": r["condition"],
            "repetition": r["repetition"],
            "role": role,
            "metric": "vllm:" + NIXL_SERIES[key],
            "status": v["status"],
            "delta": v["value"],
        }
        for role, w in r["workers"].items()
        for key, v in w["nixl"].items()
    ]


def breakdown_rows(conditions, runs):
    rows = []
    for c in conditions:
        reps = [r for r in runs if r["condition"] == c["condition"]]
        row = {
            "condition": c["condition"],
            "kind": "approximate; measured means and derived differences",
            "runs": len(reps),
            "complete_runs": sum(
                bool(r["ttft_breakdown"].get("complete")) for r in reps
            ),
        }
        for section, prefix in (("measured_ms", "measured"), ("derived_ms", "derived")):
            keys = sorted(
                {k for r in reps for k in r["ttft_breakdown"].get(section, {})}
            )
            for k in keys:
                a = across([r["ttft_breakdown"].get(section, {}).get(k) for r in reps])
                row[f"{prefix}_{k}_mean_ms"] = a["mean"]
                row[f"{prefix}_{k}_n"] = a["n"]
                if k == "unattributed_residual":
                    row[f"{prefix}_{k}_min_ms"] = a["min"]
                    row[f"{prefix}_{k}_max_ms"] = a["max"]
        for k, v in c["bottleneck"]["evidence"]["ttft_share_approx"].items():
            row[f"share_approx_{k}"] = v
        row["inconsistencies"] = ";".join(
            sorted(
                {
                    f
                    for r in reps
                    for f in r["ttft_breakdown"].get("inconsistencies", [])
                }
            )
        )
        row["bottleneck_indication"] = c["bottleneck"]["label"]
        rows.append(row)
    return rows


def report_md(ctx, table, issues):
    s = ctx["official"]
    lines = [f"# Retrospective analysis: {s['campaign']}", ""]
    if not s["complete"]:
        lines += [
            f"> **INCOMPLETE CAMPAIGN: {s['runs_selected']}/{s['runs_expected']} "
            "runs have a valid attempt.** Missing runs are unavailable, not "
            "zero; affected conditions are listed under Issues.",
            "",
        ]
    lines += [
        f"- Expected commit: `{s['expected_commit']}`",
        f"- Runs selected: {s['runs_selected']}/{s['runs_expected']}; "
        f"complete={s['complete']}; all requests succeeded="
        f"{s['all_requests_succeeded']}",
        f"- Requests: {ctx['totals']['successful']}/{ctx['totals']['requests']} "
        "successful",
        f"- Campaign files unchanged by this analysis: {ctx['read_only_ok']} "
        f"({ctx['files_fingerprinted']} files)",
        f"- Frozen QPS grid matches: {not ctx['frozen_grid_mismatch']}",
        "",
        "## Results",
        "",
        "Primary metrics are TTFT and TPOT; JCT and throughput are secondary; "
        "worker resource measurements are diagnostic context only. "
        "Mean ± sample SD (n − 1) of per-run statistics across repetitions. "
        "95% CI = mean ± t(0.975, n − 1) · SD / √n with Student's t "
        "(n = 3: t = 4.303, half-width ≈ 2.48 SD). The intervals describe "
        f"{CI_SCOPE}. `(n=k)` marks an aggregate with fewer observations than "
        "runs; `n/a` means not available, never zero.",
        "",
    ]
    lines += ["### Primary metrics: TTFT and TPOT", ""]
    lines += md_table(table_subset(table, ("TTFT", "TPOT")))
    lines += ["", "### Secondary metrics: JCT and throughput", ""]
    lines += md_table(
        table_subset(table, ("JCT", "Throughput", "Completion", "Dispatch"))
    )
    lines += [
        "",
        "### Diagnostic measurements (context, not outcomes)",
        "",
        "Means across repetitions of per-run worker measurements. They help "
        "explain the primary metrics; they are not evaluation outcomes. Queue "
        "and KV occupancy come from 10 s log samples.",
        "",
    ]
    lines += md_table(diagnostic_table(ctx["conditions"]))
    lines += [
        "",
        "## Bottleneck indications (heuristic, not causal)",
        "",
        "Labels are indicative heuristics from fixed thresholds: they are not "
        "causal findings and not statistical tests. They combine overload, "
        "queueing and preemption criteria with an approximate TTFT "
        "decomposition built from differences of measured means. The "
        "`unattributed_residual` is not measured proxy overhead and may be "
        "negative. Criteria that could not be evaluated are listed as missing.",
        "",
    ]
    for c in ctx["conditions"]:
        lines.append(f"- {c['condition']}: {c['bottleneck']['label']}")
    lines += ["", "## Issues for the E1 comparison", ""]
    for i in issues:
        lines.append(f"- **{i['severity']}** [{i['area']}] {i['finding']}")
        if i["impact_on_e1_comparison"]:
            lines.append(f"  - Impact: {i['impact_on_e1_comparison']}")
    return "\n".join(lines) + "\n"


def git_commit(path):
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def frozen_grid_problems(manifest):
    problems = []
    for c in manifest["conditions"]:
        want = FROZEN_QPS.get(c["workload"], {}).get(c["load_factor"])
        if want != c["offered_qps"]:
            problems.append(f"{c['id']}: {c['offered_qps']!r} != {want!r}")
    return problems


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "configs/official-conditions.json"
    )
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--cv-limit", type=float, default=0.10)
    parser.add_argument(
        "--inspect-model",
        action="store_true",
        help="list the local model snapshot's blob links (never reads weights)",
    )
    args = parser.parse_args()

    if not COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full 40-character commit hash")
    root_dir = args.campaign_root.resolve()
    out = args.output_dir.resolve()
    if out == root_dir or root_dir in out.parents:
        parser.error("--output-dir must be outside the campaign root")
    if out.exists():
        parser.error(f"{out} already exists; outputs are never overwritten")
    manifest = load_manifest(args.manifest)
    marker = root_dir / "campaign.json"
    found = json.loads(marker.read_text()).get("campaign") if marker.exists() else None
    if found != manifest["campaign"]:
        raise SystemExit(
            f"Campaign root belongs to {found!r}, not {manifest['campaign']!r}"
        )
    started = datetime.now().astimezone()

    before = fingerprint(root_dir)
    traces = load_traces(manifest, args.root.resolve())
    official = campaign(root_dir, manifest, args.expected_commit, traces)

    runs, pooled = [], {}
    for entry in official["runs"]:
        sel = entry["selected"]
        if not sel:
            continue
        sel = {**sel, "repetition": entry["repetition"]}
        run, ttft, tpot, jct = analyze_run(
            sel, manifest["_by_id"][entry["condition"]], manifest
        )
        runs.append(run)
        pooled[run["run_id"]] = {"ttft": ttft, "tpot": tpot, "jct": jct}

    jobs = {}
    for r in runs:
        jobs.setdefault(r["repetition"], set()).add(r["job_id"])
    envs = {}
    for rep, ids in sorted(jobs.items()):
        for job_id in sorted(ids):
            key = rep if len(ids) == 1 else f"{rep}:{job_id}"
            envs[key] = job_environment(root_dir / "jobs" / job_id, args.inspect_model)
    environment = consistency(envs)
    manifest_sha = sha256_file(args.manifest)
    manifest_copy_mismatch = [
        k for k, e in envs.items() if e["manifest_sha256"] != manifest_sha
    ]

    conditions, variability = condition_tables(runs, pooled, manifest, args.cv_limit)
    rep_effects = repetition_effects(runs, conditions)

    nixl_by_status = {}
    for r in runs:
        for row in nixl_rows(r):
            if row["status"] not in ("zero", "nonzero"):
                nixl_by_status.setdefault(
                    f"{row['role']} {row['metric']}: {row['status']}", []
                ).append(row["run_id"])
    nixl_summary = {}
    for r in runs:
        for row in nixl_rows(r):
            key = f"{row['role']} {row['metric']}"
            nixl_summary.setdefault(key, {})
            nixl_summary[key][row["status"]] = (
                nixl_summary[key].get(row["status"], 0) + 1
            )

    after = fingerprint(root_dir)
    changed = sorted(
        k for k in set(before) | set(after) if before.get(k) != after.get(k)
    )
    ctx = {
        "official": official,
        "runs": runs,
        "conditions": conditions,
        "variability": variability,
        "rep_effects": rep_effects,
        "environment": environment,
        "envs": envs,
        "nixl_by_status": nixl_by_status,
        "frozen_grid_mismatch": frozen_grid_problems(manifest),
        "manifest_copy_mismatch": manifest_copy_mismatch,
        "read_only_ok": not changed,
        "changed_files": changed,
        "files_fingerprinted": len(before),
        "cv_limit": args.cv_limit,
        "totals": {
            "requests": sum(r["requests"] for r in runs),
            "successful": sum(r["successful"] for r in runs),
        },
    }
    issues = collect_issues(ctx)

    summary = {
        "campaign": manifest["campaign"],
        "generated": {
            "started": started.isoformat(),
            "finished": datetime.now().astimezone().isoformat(),
            "script_sha256": sha256_file(Path(__file__)),
            "analysis_repo_commit": git_commit(ROOT),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "host": platform.node(),
            "argv": sys.argv,
        },
        "inputs": {
            "campaign_root": str(root_dir),
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": manifest_sha,
            "expected_commit": args.expected_commit,
        },
        "checks": {
            "read_only": {
                "campaign_unchanged": not changed,
                "files_fingerprinted": len(before),
                "changed_files": changed,
            },
            "complete": official["complete"],
            "all_requests_succeeded": official["all_requests_succeeded"],
            "runs_selected": official["runs_selected"],
            "runs_expected": official["runs_expected"],
            "requests": ctx["totals"],
            "frozen_qps_grid_matches": not ctx["frozen_grid_mismatch"],
            "job_manifest_copies_match": not manifest_copy_mismatch,
            "environment_consistent": all(
                row["consistent"] or row["expected_to_vary"] for row in environment
            ),
            "nixl_metrics_all_present": not nixl_by_status,
            "client_limited_runs": [
                r["run_id"] for r in runs if r["timing"]["client_limited"] is True
            ],
            "client_limited_unknown_runs": [
                r["run_id"] for r in runs if r["timing"]["client_limited"] is None
            ],
        },
        "definitions": {
            "arrival_error": "actual_arrival - expected_arrival (client task start)",
            "send_lag": "request_sent - actual_arrival (last body chunk handed "
            "to the transport)",
            "dispatch_qps": "(N - 1) / span of actual_arrival",
            "throughput": "successful requests / benchmark duration incl. drain",
            "latency": "successful requests only; per-run statistics, then mean "
            "and sample SD (n - 1) across repetitions",
            "pooled": "request-level percentiles over all repetitions combined",
            "ci95": "mean ± t(0.975, n - 1) * SD / sqrt(n), Student's t for "
            "df = 1..30; not computed beyond the table or for n < 2 (no normal "
            "approximation)",
            "ci95_scope": CI_SCOPE,
            "n": "number of available observations; n_missing counts runs "
            "whose value was missing",
            "missing": "null in JSON and empty in CSV; never substituted by zero",
            "cv": "sample SD / mean across repetitions",
            "nixl_status": "missing = absent from a metrics snapshot; zero = "
            "present and unchanged; NixlConnector pre-registers its counters at 0",
            "ttft_breakdown": "approximate. measured_ms: client TTFT mean and "
            "worker histogram means; derived_ms: prefill_other = prefill e2e - "
            "queue - compute, unattributed_residual = client TTFT - prefill e2e "
            "- decode TTFT. The residual is not measured proxy overhead and is "
            "kept when negative",
            "bottleneck": "indicative heuristic, not a causal finding; criteria "
            "that cannot be evaluated are reported as missing",
        },
        "issues": issues,
        "environment": {"by_repetition": envs, "comparison": environment},
        "nixl_status_counts": nixl_summary,
        "repetition_effects": rep_effects,
        "conditions": conditions,
        "runs": runs,
        "attempts": [
            {"run_id": r["run_id"], "attempts": r["attempts"]} for r in official["runs"]
        ],
    }

    out.mkdir(parents=True)
    table = main_table(conditions)
    write_text(
        out / "retrospective-summary.json",
        json.dumps(summary, indent=2, default=str) + "\n",
    )
    write_text(out / "campaign-fingerprint.json", json.dumps(before, indent=1) + "\n")
    write_text(out / "report.md", report_md(ctx, table, issues))
    write_csv(out / "table_main.csv", table)
    write_csv(out / "table_primary.csv", table_subset(table, ("TTFT", "TPOT")))
    write_csv(
        out / "table_secondary.csv",
        table_subset(table, ("JCT", "Throughput", "Completion", "Dispatch")),
    )
    write_csv(out / "table_diagnostic.csv", diagnostic_table(conditions))
    write_csv(out / "conditions.csv", condition_rows(conditions))
    write_csv(out / "runs.csv", [run_row(r) for r in runs])
    write_csv(out / "arrival_timing.csv", [timing_row(r) for r in runs])
    write_csv(out / "workers.csv", [w for r in runs for w in worker_rows(r)])
    write_csv(out / "nixl_metrics.csv", [n for r in runs for n in nixl_rows(r)])
    write_csv(out / "ttft_breakdown.csv", breakdown_rows(conditions, runs))
    write_csv(out / "variability.csv", variability)
    write_csv(out / "repetition_effects.csv", rep_effects)
    write_csv(out / "environment.csv", environment)
    write_csv(out / "issues.csv", issues)

    print(
        f"{manifest['campaign']}: {official['runs_selected']}/"
        f"{official['runs_expected']} runs; requests "
        f"{ctx['totals']['successful']}/{ctx['totals']['requests']} successful; "
        f"campaign unchanged={not changed}"
    )
    for sev in ("critical", "major", "minor", "info"):
        n = sum(i["severity"] == sev for i in issues)
        if n:
            print(f"  {sev}: {n} issue(s)")
    for i in issues:
        if i["severity"] in ("critical", "major"):
            print(f"  [{i['severity']}] {i['area']}: {i['finding']}")
    print(f"Outputs: {out}")
    if changed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
