# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate and summarise E1 mixed-mode pilot and diagnostic runs.

Run with the workload environment (numpy, regex). B0's own analyzer is
imported from ``--b0-root`` and its ``validate_attempt`` is applied unchanged
to every benchmark and activation attempt, using an in-memory copy of the
official manifest in which the plan's repetition label (``pilot`` or
``diagnostic``) is an extra repetition; the manifest file is never changed.
The only B0 reason removed is the expected ``prefill ran with
enforce_eager=True`` for E1 arms; arm-specific checks are added on top.

Modes:

``--validate-attempt DIR [--write]``  one attempt; exit 1 if invalid
``--first-valid RUN_DIR``             print the first valid attempt, if any
``--root OUTPUT_ROOT --output DIR``   summary of a whole plan (new DIR)

Execution evidence is taken from the server logs: compiled workers (both B0
workers, the E1 decoder) must log torch.compile or a compile-cache load and
CUDA-graph capture during startup, the eager E1 prefill worker neither; any
compile or capture line inside the timed window (between
``log-offsets-at-benchmark-start.json`` and ``log-offsets-at-shutdown.json``)
is flagged ``compilation_during_benchmark``. Timed runs must show no DEBUG
logging, no probe and no ``--cudagraph-metrics`` tables.

Missing values stay null and are never read as zero. A pilot has one run per
arm and condition, so its paired differences are descriptive, not inference.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import regex as re

ALLOWED_E1_REASONS = {"prefill ran with enforce_eager=True"}
LAUNCH = re.compile(r"^E1_LAUNCH (\{.*\})\s*$", re.M)
STARTUP_VALUES = {
    "available_kv_cache_gib": re.compile(r"Available KV cache memory: ([\d.]+) GiB"),
    "gpu_kv_cache_tokens": re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
    "model_loading_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
    "cudagraph_pool_actual_gib": re.compile(
        r"CUDA graph pool memory: ([\d.]+) GiB \(actual\)"
    ),
}
PROFILE = re.compile(
    r"Memory profiling takes ([\d.]+) seconds\. Total non KV cache memory: "
    r"([\d.]+)GiB; torch peak memory increase: ([\d.]+)GiB; total consumed "
    r"\(from mem_get_info\): ([\d.]+)GiB; weights memory: ([\d.]+)GiB\."
)
PROFILE_KEYS = (
    "profile_seconds",
    "non_kv_cache_gib",
    "torch_peak_increase_gib",
    "total_consumed_gib",
    "weights_gib",
)
# Llama-3.1-8B MLP: the chunked path lowers a layer's peak only above
# C * 3I / (3I - H) rows (H = 4096, I = 14336), about 4527 at C = 4096.
HIDDEN, INTERMEDIATE = 4096, 14336
LATENCY = ("ttft", "tpot", "jct")
STATS = ("mean", "p50", "p95", "p99")


sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_e1_correctness import (  # noqa: E402
    COMPILE_ACTIVITY,
    compile_evidence,
    cudagraph_runtime,
)

DEBUG_LINE = re.compile(r"(?:^|\s)DEBUG \d\d-\d\d ", re.M)
COMPILED_ROLES = {"b0": ("prefill", "decode")}
E1_COMPILED_ROLES = ("decode",)


def load_b0(b0_root: Path):
    sys.path.insert(0, str(b0_root / "analysis"))
    import analyze_official

    return analyze_official


def log_parts(attempt: Path, role: str) -> tuple[str, str | None]:
    """Startup text before the timed window, and the window text (or None)."""
    path = attempt / f"{role}.log"
    data = path.read_bytes() if path.exists() else b""
    try:
        start = json.loads(text(attempt / "log-offsets-at-benchmark-start.json"))
        end = json.loads(text(attempt / "log-offsets-at-shutdown.json"))
    except ValueError:
        return data.decode(errors="replace"), None
    a, b = start.get(f"{role}.log"), end.get(f"{role}.log")
    if a is None or b is None:
        return data.decode(errors="replace"), None
    return data[:a].decode(errors="replace"), data[a:b].decode(errors="replace")


def distribution(values: list) -> dict:
    """n, mean, p50, p95, p99 and max; null statistics when there are no values."""
    v = sorted(x for x in values if x is not None)
    if not v:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None,
                "max": None}  # fmt: skip

    def q(f: float) -> float:
        i = (len(v) - 1) * f
        lo = math.floor(i)
        hi = min(lo + 1, len(v) - 1)
        return v[lo] + (v[hi] - v[lo]) * (i - lo)

    return {"n": len(v), "mean": sum(v) / len(v), "p50": q(0.5), "p95": q(0.95),
            "p99": q(0.99), "max": v[-1]}  # fmt: skip


def execution_evidence(attempt: Path, arm: str, run_type: str, cfg: dict) -> dict:
    """Compile/capture evidence, timed-window activity, DEBUG and metrics use."""
    compiled_roles = COMPILED_ROLES.get(arm, E1_COMPILED_ROLES)
    reasons, flags, out = [], [], {}
    offsets = (attempt / "log-offsets-at-benchmark-start.json").exists()
    if not offsets:
        reasons.append("missing log-offsets-at-benchmark-start.json")
    for role in ("prefill", "decode"):
        startup, window = log_parts(attempt, role)
        ev = compile_evidence(startup)
        if role in compiled_roles and not (
            ev["compiled"] and ev["cudagraphs_captured"]
        ):
            reasons.append(f"{role} log shows no compilation or CUDA-graph capture")
        if role not in compiled_roles and (ev["compiled"] or ev["cudagraphs_captured"]):
            reasons.append(f"eager {role} logged compilation or CUDA-graph capture")
        activity = len(COMPILE_ACTIVITY.findall(window)) if window is not None else None
        if activity:
            flags.append(f"compilation_during_benchmark:{role}")
        full = startup + (window or "")
        debug = bool(DEBUG_LINE.search(full))
        runtime = cudagraph_runtime(window if window is not None else full)
        if debug:
            reasons.append(f"{role} log has DEBUG lines in a non-memory run")
        if run_type == "benchmark" and cudagraph_runtime(full) is not None:
            reasons.append(f"{role} logged CUDA-graph metrics in a timed run")
        out[role] = {
            **ev,
            "compile_activity_in_window": activity,
            "debug_logging": debug,
            "cudagraph_runtime_in_window": runtime,
        }
    if cfg.get("VLLM_LOGGING_LEVEL") not in (None, "", "INFO"):
        reasons.append(f"VLLM_LOGGING_LEVEL={cfg.get('VLLM_LOGGING_LEVEL')}")
    return {"reasons": reasons, "flags": flags, "roles": out}


def arrival_error(attempt: Path) -> dict:
    """actual_arrival - expected_arrival over all requests, as in B0's analysis."""
    try:
        results = json.loads(text(attempt / "result.json"))["results"]
    except (ValueError, KeyError):
        return distribution([])
    return distribution(
        [
            r["actual_arrival"] - r["expected_arrival"]
            for r in results
            if r.get("actual_arrival") is not None
            and r.get("expected_arrival") is not None
        ]
    )


def manifest_for(ao, b0_root: Path, plan: dict) -> tuple[dict, dict]:
    m = ao.load_manifest(b0_root / "configs/official-conditions.json")
    m["repetitions"] = [*m["repetitions"], plan["repetition_label"]]
    return m, ao.load_traces(m, b0_root)


def read_config(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        key, sep, value = line.partition("=")
        if sep:
            out[key] = value.strip("'\"")
    return out


def text(path: Path) -> str:
    return path.read_text(errors="replace") if path.exists() else ""


def launch_records(attempt: Path) -> dict:
    found = {}
    for role in ("prefill", "decode", "proxy"):
        records = [json.loads(m) for m in LAUNCH.findall(text(attempt / f"{role}.log"))]
        found[role] = records
    return found


def startup_memory(log: str) -> dict:
    out = {}
    for key, pattern in STARTUP_VALUES.items():
        match = pattern.search(log)
        out[key] = float(match.group(1).replace(",", "")) if match else None
    match = PROFILE.search(log)
    for i, key in enumerate(PROFILE_KEYS):
        out[key] = float(match.group(i + 1)) if match else None
    return out


def launch_problems(records: dict, spec: dict, cfg: dict, run_type: str) -> list:
    problems = []
    roles = ("prefill",) if run_type == "memory" else ("prefill", "decode", "proxy")
    for role in roles:
        if len(records.get(role, [])) != 1:
            problems.append(f"{role}: {len(records.get(role, []))} E1_LAUNCH records")
    if problems:
        return problems
    want = {
        "prefill": {
            "exec_mode": "mixed",
            "enforce_eager": True,
            "chunk": spec["chunk"],
            "probe": spec["probe"] and run_type == "activation",
            "served_model_name": "b0",
            "gpu_memory_utilization": cfg.get("GPU_MEMORY_UTILIZATION"),
            "max_num_seqs": cfg.get("PREFILL_MAX_NUM_SEQS"),
            "cudagraph_metrics": "1" if run_type == "activation" else "0",
        },
        "decode": {
            "exec_mode": "mixed",
            "enforce_eager": False,
            "chunk": 0,
            "probe": False,
            "served_model_name": "b0",
            "gpu_memory_utilization": cfg.get("GPU_MEMORY_UTILIZATION"),
            "max_num_seqs": cfg.get("DECODE_MAX_NUM_SEQS"),
            "cudagraph_metrics": "1" if run_type == "activation" else "0",
        },
        "proxy": {"proxy": "research"},
    }
    for role in roles:
        got = records[role][0]
        for key, value in want[role].items():
            if got.get(key) != value:
                problems.append(f"{role} launch {key}={got.get(key)!r}, want {value!r}")
    return problems


GROUP = {None: "modules", "step": "steps", "exec": "exec"}


def probe_records(attempt: Path) -> dict:
    out = {"modules": [], "steps": [], "exec": [], "other_roles": []}
    for path in sorted((attempt / "probe").glob("*.jsonl")):
        if not path.name.startswith("prefill-"):
            out["other_roles"].append(path.name)
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                out[GROUP[r.get("kind")]].append(r)
    for records in out.values():
        if records and isinstance(records[0], dict):
            records.sort(key=lambda r: r["t0"])
    return out


def activation_summary(attempt: Path, chunk: int) -> dict:
    """E1 activation on the prefill worker during the benchmark window."""
    probe = probe_records(attempt)
    result = json.loads(text(attempt / "result.json") or "{}")
    start, duration = result.get("start_unix"), result.get("duration")
    summary = {"window_available": start is not None and duration is not None}
    if not summary["window_available"]:
        return summary
    end = start + duration
    fw = [r for r in probe["modules"] if start <= r["t0"] <= end and r["mlp_rows"]]
    rows = [r["mlp_rows"][0] for r in fw]
    threshold = math.ceil(chunk * 3 * INTERMEDIATE / (3 * INTERMEDIATE - HIDDEN))
    bands = {
        "1-512": 0,
        f"513-{chunk}": 0,
        f"{chunk + 1}-{threshold}": 0,
        f"{threshold + 1}-8192": 0,
        ">8192": 0,
    }
    for n in rows:
        if n <= 512:
            bands["1-512"] += 1
        elif n <= chunk:
            bands[f"513-{chunk}"] += 1
        elif n <= threshold:
            bands[f"{chunk + 1}-{threshold}"] += 1
        elif n <= 8192:
            bands[f"{threshold + 1}-8192"] += 1
        else:
            bands[">8192"] += 1
    over = [r for r in fw if r["mlp_rows"][0] > chunk]
    chunked = [r for r in fw if r["chunked_calls"] > 0]
    tokens = sum(rows)
    # E1 splits n rows into ceil(n / C) chunks; the last holds the remainder.
    pieces = [math.ceil(r["mlp_rows"][0] / chunk) for r in chunked] if chunk else []
    remainders = [r["mlp_rows"][0] - chunk * (n - 1) for r, n in zip(chunked, pieces)]
    remainder_bands = {"1-512": 0, "513-2048": 0, f"2049-{chunk - 1}": 0,
                       f"{chunk} (exact multiple)": 0}  # fmt: skip
    for m in remainders:
        if m <= 512:
            remainder_bands["1-512"] += 1
        elif m <= 2048:
            remainder_bands["513-2048"] += 1
        elif m < chunk:
            remainder_bands[f"2049-{chunk - 1}"] += 1
        else:
            remainder_bands[f"{chunk} (exact multiple)"] += 1
    summary.update(
        {
            "prefill_forwards": len(fw),
            "forwards_over_chunk": len(over),
            "forwards_chunked": len(chunked),
            "forwards_chunked_fraction": len(chunked) / len(fw) if fw else None,
            "tokens": tokens,
            "tokens_in_chunked_forwards": sum(r["mlp_rows"][0] for r in chunked),
            "tokens_chunked_fraction": (
                sum(r["mlp_rows"][0] for r in chunked) / tokens if tokens else None
            ),
            "forwards_in_peak_increase_band": bands[f"{chunk + 1}-{threshold}"],
            "peak_reduction_threshold_rows": threshold,
            "row_bands": bands,
            "max_rows": max(rows) if rows else None,
            "rows_per_forward": distribution(rows),
            "rows_per_chunked_forward": distribution(
                [r["mlp_rows"][0] for r in chunked]
            ),
            "chunks_per_chunked_forward": {
                str(n): pieces.count(n) for n in sorted(set(pieces))
            },
            "remainder_rows": distribution(remainders),
            "remainder_bands": remainder_bands if chunked else None,
            "chunking_consistent": all(
                (r["chunked_calls"] == r["mlp_layers"]) == (r["mlp_rows"][0] > chunk)
                and r["unchunked_over_limit"] == 0
                and r["max_gate_up_rows"] <= chunk
                for r in fw
            ),
            "steps_in_window": sum(
                1 for r in probe["steps"] if start <= r["t0"] <= end and r["tokens"]
            ),
            "exec": probe["exec"][:1],
        }
    )
    return summary


def validate(ao, attempt: Path, plan: dict, m: dict, traces: dict) -> dict:
    attempt = Path(attempt)
    meta_path = attempt / "attempt.json"
    if not meta_path.exists():
        return {
            "path": str(attempt),
            "execution_valid": False,
            "reasons": ["no attempt.json"],
        }
    meta = json.loads(meta_path.read_text())
    arm, run_type = meta.get("arm"), meta.get("type")
    spec = plan["arms"].get(arm)
    cfg = read_config(attempt / "config.env")
    reasons = []
    if meta.get("plan") != plan["plan"] or spec is None:
        return {"path": str(attempt), "execution_valid": False,
                "reasons": ["attempt does not belong to this plan"]}  # fmt: skip
    planned = next((r for r in plan["runs"] if r["position"] == meta["position"]), None)
    if planned is None or (planned["arm"], planned["type"], planned["condition"]) != (
        arm,
        run_type,
        meta.get("condition"),
    ):
        reasons.append("attempt differs from its plan position")
    expected_cfg = {
        "ARM": arm,
        "RUN_TYPE": run_type,
        "ARM_EXEC_MODE": spec["exec_mode"],
        "ARM_CHUNK": str(spec["chunk"]),
        "ARM_PROBE": str(spec["probe"]).lower(),
        "PLAN_ID": plan["plan"],
    }
    reasons += [
        f"config {k}={cfg.get(k)!r}, expected {v!r}"
        for k, v in expected_cfg.items()
        if cfg.get(k) != v
    ]
    commit = meta.get("b0_commit") if arm == "b0" else meta.get("e1_commit")
    logs = {r: text(attempt / f"{r}.log") for r in ("prefill", "decode")}
    launches = launch_records(attempt)

    if run_type == "memory":
        record = {"path": str(attempt), "attempt": attempt.name}
        if not (attempt / "FINISHED").exists():
            reasons.append("missing FINISHED marker")
        if (attempt / "INCOMPLETE").exists():
            reasons.append("INCOMPLETE marker present")
        if text(attempt / "git-commit.txt").strip() != commit:
            reasons.append("commit differs from the plan's expected commit")
        if text(attempt / "git-status.txt").strip():
            reasons.append("tracked working tree was not clean")
        record["kv_capacity"] = ao.kv_capacity(attempt / "prefill-metrics-before.txt")
        if record["kv_capacity"] is None:
            reasons.append("no KV capacity in prefill metrics")
        record["startup_memory"] = {"prefill": startup_memory(logs["prefill"])}
        if record["startup_memory"]["prefill"]["torch_peak_increase_gib"] is None:
            reasons.append("DEBUG memory profiling line missing")
        want_eager = "enforce_eager=True" if arm != "b0" else "enforce_eager=False"
        if want_eager not in logs["prefill"]:
            reasons.append(f"prefill log does not confirm {want_eager}")
        record["execution_evidence"] = {"prefill": compile_evidence(logs["prefill"])}
    else:
        record = ao.validate_attempt(attempt, m, commit, traces)
        b0_reasons = record.get("reasons", [])
        if arm != "b0":
            b0_reasons = [r for r in b0_reasons if r not in ALLOWED_E1_REASONS]
            if "enforce_eager=True" not in logs["prefill"]:
                reasons.append("prefill log does not confirm enforce_eager=True")
        reasons = b0_reasons + reasons
        record["startup_memory"] = {r: startup_memory(logs[r]) for r in logs}
        evidence = execution_evidence(attempt, arm, run_type, cfg)
        reasons += evidence["reasons"]
        record["flags"] = [*record.get("flags", []), *evidence["flags"]]
        record["execution_evidence"] = evidence["roles"]
        record["arrival_error_s"] = arrival_error(attempt)
        probe_dir = attempt / "probe"
        has_probe = probe_dir.exists() and any(probe_dir.iterdir())
        if run_type == "benchmark" and (spec["probe"] or has_probe):
            reasons.append("probe loaded in a timed benchmark run")
        if run_type == "activation":
            record["activation"] = activation_summary(attempt, plan["chunk_size"])
            act = record["activation"]
            if not act.get("prefill_forwards"):
                reasons.append("no prefill probe records in the benchmark window")
            elif not act.get("chunking_consistent"):
                reasons.append("probe records show inconsistent chunking")
            ex = act.get("exec") or []
            if not ex or (
                ex[0]["enforce_eager"],
                ex[0]["hybrid_prefill_chunk_size"],
            ) != (
                True,
                plan["chunk_size"],
            ):
                reasons.append("prefill exec record is not eager with the E1 chunk")
    if arm == "b0":
        if any(launches.values()):
            reasons.append("E1 launch record in a B0 anchor run")
    else:
        reasons += launch_problems(launches, spec, cfg, run_type)
    record.update(
        arm=arm,
        type=run_type,
        position=meta.get("position"),
        condition=meta.get("condition"),
        launch=launches,
        execution_valid=not reasons,
        reasons=reasons,
    )
    return record


def first_valid(ao, run_dir: Path, plan, m, traces):
    for attempt in ao.attempts_of(run_dir):
        if validate(ao, attempt, plan, m, traces)["execution_valid"]:
            return attempt
    return None


def run_dir_of(root: Path, plan: dict, r: dict, seed: int) -> Path:
    name = (
        f"memory-{r['position']}"
        if r["type"] == "memory"
        else f"{r['condition']}-seed{seed}-{plan['repetition_label']}"
    )
    return root / "runs" / r["arm"] / name


def flat(rec: dict) -> dict:
    row = {
        k: rec.get(k)
        for k in ("position", "type", "arm", "condition", "attempt", "execution_valid")
    }
    row["reasons"] = "; ".join(rec.get("reasons", []))
    row["flags"] = ";".join(rec.get("flags", []) or [])
    for metric in LATENCY:
        for s in STATS:
            row[f"{metric}_{s}_ms"] = (rec.get(f"{metric}_ms") or {}).get(s)
    for key in (
        "achieved_throughput_req_s",
        "output_token_throughput",
        "dispatch_qps",
        "trace_realized_qps",
        "dispatch_lag_p99_s",
        "total_requests",
        "successful_requests",
        "failed_requests",
        "completion_rate",
    ):
        row[key] = rec.get(key)
    err = rec.get("arrival_error_s") or {}
    for s in ("mean", "p95", "p99", "max"):
        row[f"arrival_error_{s}_s"] = err.get(s)
    evidence = rec.get("execution_evidence") or {}
    for role in ("prefill", "decode"):
        w = (rec.get("workers") or {}).get(role) or {}
        kv = w.get("kv_capacity")
        if kv is None and role == "prefill":
            kv = rec.get("kv_capacity")  # memory runs: prefill only
        row[f"{role}_kv_tokens"] = (kv or {}).get("kv_tokens")
        mem = (rec.get("startup_memory") or {}).get(role) or {}
        for key in (
            "available_kv_cache_gib",
            "model_loading_gib",
            "torch_peak_increase_gib",
            "non_kv_cache_gib",
            "cudagraph_pool_actual_gib",
        ):
            row[f"{role}_{key}"] = mem.get(key)
        for key in (
            "gpu_util_mean_pct",
            "kv_usage_mean_pct",
            "kv_usage_max_pct",
            "waiting_max",
            "preemptions",
            "local_prefix_hit_ratio",
            "nixl_failed",
            "nixl_xfer_time_mean_s",
        ):
            row[f"{role}_{key}"] = w.get(key)
        ev = evidence.get(role) or {}
        row[f"{role}_compiled"] = ev.get("compiled")
        row[f"{role}_cudagraphs_captured"] = ev.get("cudagraphs_captured")
        row[f"{role}_compile_cache"] = ev.get("compile_cache")
        row[f"{role}_compile_activity_in_window"] = ev.get("compile_activity_in_window")
        runtime = ev.get("cudagraph_runtime_in_window") or {}
        row[f"{role}_cudagraph_replay_fraction"] = runtime.get("graph_replay_fraction")
    act = rec.get("activation") or {}
    for key in (
        "prefill_forwards",
        "forwards_chunked",
        "forwards_chunked_fraction",
        "tokens_chunked_fraction",
        "forwards_in_peak_increase_band",
        "tokens",
        "tokens_in_chunked_forwards",
        "max_rows",
    ):
        row[f"activation_{key}"] = act.get(key)
    for key in ("rows_per_forward", "remainder_rows"):
        dist = act.get(key) or {}
        for s in ("p50", "p95", "max"):
            row[f"activation_{key}_{s}"] = dist.get(s)
    row["activation_remainder_bands"] = (
        json.dumps(act["remainder_bands"]) if act.get("remainder_bands") else None
    )
    row["activation_chunks_per_chunked_forward"] = (
        json.dumps(act["chunks_per_chunked_forward"])
        if act.get("chunks_per_chunked_forward")
        else None
    )
    return row


PRIMARY = [f"{m}_{s}_ms" for m in ("ttft", "tpot") for s in ("mean", "p95", "p99")]
PAIRED = [f"{m}_{s}_ms" for m in LATENCY for s in STATS] + [
    "achieved_throughput_req_s",
    "output_token_throughput",
    "completion_rate",
    "failed_requests",
    "prefill_nixl_failed",
    "decode_nixl_failed",
    "dispatch_qps",
    "dispatch_lag_p99_s",
    "arrival_error_mean_s",
    "arrival_error_p99_s",
    "arrival_error_max_s",
    "prefill_kv_tokens",
    "prefill_available_kv_cache_gib",
    "decode_kv_tokens",
    "prefill_gpu_util_mean_pct",
    "decode_gpu_util_mean_pct",
    "prefill_preemptions",
    "decode_preemptions",
    "prefill_waiting_max",
    "decode_waiting_max",
    "decode_kv_usage_mean_pct",
    "decode_local_prefix_hit_ratio",
    "prefill_nixl_xfer_time_mean_s",
]


def diff(a, b):
    """Absolute and percentage difference a - b; null if either is missing."""
    if a is None or b is None:
        return None, None
    return a - b, 100 * (a - b) / b if b else None


def paired_rows(rows: list[dict]) -> list[dict]:
    by = {(r["condition"], r["arm"]): r for r in rows if r["type"] == "benchmark"}
    out = []
    for cond in sorted({c for c, _ in by}):
        for label, x, y in (
            ("e1-on minus e1-off", "e1-on", "e1-off"),
            ("e1-off minus b0 (eager prefill vs compiled)", "e1-off", "b0"),
        ):
            rx, ry = by.get((cond, x)), by.get((cond, y))
            row = {"condition": cond, "comparison": label}
            for key in PAIRED:
                d, rel = diff(
                    (rx or {}).get(key) if rx and rx["execution_valid"] else None,
                    (ry or {}).get(key) if ry and ry["execution_valid"] else None,
                )
                row[f"{key}_diff"] = d
                row[f"{key}_pct"] = rel
            out.append(row)
    return out


def memory_summary(rows: list[dict]) -> dict:
    out = {}
    for arm in sorted({r["arm"] for r in rows if r["type"] == "memory"}):
        reps = [r for r in rows if r["type"] == "memory" and r["arm"] == arm]
        out[arm] = {
            key: [r.get(key) for r in reps]
            for key in (
                "prefill_kv_tokens",
                "prefill_available_kv_cache_gib",
                "prefill_torch_peak_increase_gib",
                "prefill_non_kv_cache_gib",
                "prefill_model_loading_gib",
                "prefill_cudagraph_pool_actual_gib",
            )
        }
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def _table(header: list[str], rows: list[list]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(fmt(v) for v in r) + " |" for r in rows),
    ]


def _paired_cell(p: dict, key: str) -> str:
    d, pct = p.get(f"{key}_diff"), p.get(f"{key}_pct")
    return f"{fmt(d)} ({fmt(pct)}%)" if pct is not None else fmt(d)


SECONDARY = [
    ("JCT mean ms", "jct_mean_ms"),
    ("JCT P99 ms", "jct_p99_ms"),
    ("throughput req/s", "achieved_throughput_req_s"),
    ("completion rate", "completion_rate"),
    ("failed requests", "failed_requests"),
    ("prefill NIXL failed", "prefill_nixl_failed"),
    ("decode NIXL failed", "decode_nixl_failed"),
    ("arrival error mean s", "arrival_error_mean_s"),
    ("arrival error P99 s", "arrival_error_p99_s"),
    ("dispatch lag P99 s", "dispatch_lag_p99_s"),
]


def report(plan: dict, rows: list[dict], paired: list[dict], memory: dict) -> str:
    lines = [f"# {plan['plan']} summary", ""]
    valid = sum(bool(r["execution_valid"]) for r in rows)
    lines += [
        f"Runs with a valid attempt: {valid}/{len(plan['runs'])}.",
        "",
        "One run per arm and condition: differences are descriptive only, not",
        "statistical inference, and are not a performance finding; no",
        "significance can be inferred from one observation per condition. The",
        "B0 WL1 2x TPOT tails varied by 11-15% CV across repetitions, so",
        "differences of that size are within run-to-run variation. Missing",
        "values are n/a, never zero. TTFT and TPOT are the primary metrics;",
        "JCT and throughput are secondary; the rest are diagnostic.",
        "",
        "## Runs",
        "",
    ]
    benchmark = [r for r in rows if r["type"] != "memory"]
    lines += _table(
        ["pos", "type", "arm", "condition", "valid", "TTFT mean", "TTFT P95",
         "TTFT P99", "TPOT mean", "TPOT P95", "TPOT P99", "JCT mean", "req/s",
         "completion", "flags"],
        [[r.get(k) for k in ("position", "type", "arm", "condition",
                             "execution_valid", "ttft_mean_ms", "ttft_p95_ms",
                             "ttft_p99_ms", "tpot_mean_ms", "tpot_p95_ms",
                             "tpot_p99_ms", "jct_mean_ms",
                             "achieved_throughput_req_s", "completion_rate",
                             "flags")] for r in benchmark],
    )  # fmt: skip
    lines += ["", "Execution evidence per run (startup logs; window = timed run):", ""]
    lines += _table(
        ["pos", "arm", "prefill compiled", "prefill graphs", "decode compiled",
         "decode graphs", "prefill cache", "decode cache",
         "compile lines in window (P/D)", "arrival err P99 s", "dispatch lag P99 s"],
        [[r["position"], r["arm"], r.get("prefill_compiled"),
          r.get("prefill_cudagraphs_captured"), r.get("decode_compiled"),
          r.get("decode_cudagraphs_captured"), r.get("prefill_compile_cache"),
          r.get("decode_compile_cache"),
          f"{fmt(r.get('prefill_compile_activity_in_window'))}/"
          f"{fmt(r.get('decode_compile_activity_in_window'))}",
          r.get("arrival_error_p99_s"), r.get("dispatch_lag_p99_s")]
         for r in benchmark],
    )  # fmt: skip
    invalid = [r for r in rows if not r["execution_valid"]]
    if invalid:
        lines += ["", "## Invalid or missing runs", ""]
        lines += [
            f"- {r['position']} {r['arm']} {r['condition']}: {r['reasons']}"
            for r in invalid
        ]
    flagged = [r for r in rows if "compilation_during_benchmark" in (r["flags"] or "")]
    if flagged:
        lines += ["", "## Compilation logged inside the timed window", ""]
        lines += [f"- {r['position']} {r['arm']} {r['condition']}" for r in flagged]
    if paired:
        lines += ["", "## Paired differences, primary metrics (single runs)", ""]
        lines += ["Absolute difference in ms (percentage of the reference arm).", ""]
        lines += _table(
            ["condition", "comparison", "TTFT mean", "TTFT P95", "TTFT P99",
             "TPOT mean", "TPOT P95", "TPOT P99"],
            [[p["condition"], p["comparison"],
              *(_paired_cell(p, k) for k in PRIMARY)] for p in paired],
        )  # fmt: skip
        lines += ["", "## Paired differences, secondary and execution metrics", ""]
        lines += _table(
            ["condition", "comparison", *(name for name, _ in SECONDARY)],
            [[p["condition"], p["comparison"],
              *(_paired_cell(p, k) for _, k in SECONDARY)] for p in paired],
        )  # fmt: skip
    lines += [
        "",
        "## Activation memory",
        "",
        "The activation peak (vLLM's torch peak memory increase during memory",
        "profiling) is logged only at DEBUG level, so it is measured only in the",
        "untimed memory runs. Timed runs report it as n/a by design; startup KV",
        "capacity is available in every run.",
    ]
    if memory:
        lines += [""]
        for arm, values in memory.items():
            lines.append(f"- {arm}: " + json.dumps(values))
    act = [r for r in rows if r["type"] == "activation"]
    if act:
        lines += [
            "",
            "## E1 activation on the prefill worker (probe runs, untimed)",
            "",
        ]
        lines += _table(
            ["condition", "forwards", "chunked", "chunked fraction", "tokens",
             "tokens in chunked", "token fraction", "rows P50", "rows P95",
             "rows max", "remainder P50", "remainder max", "peak-increase band",
             "chunks per forward", "remainder bands", "decode graph replay"],
            [[r["condition"], r.get("activation_prefill_forwards"),
              r.get("activation_forwards_chunked"),
              r.get("activation_forwards_chunked_fraction"),
              r.get("activation_tokens"),
              r.get("activation_tokens_in_chunked_forwards"),
              r.get("activation_tokens_chunked_fraction"),
              r.get("activation_rows_per_forward_p50"),
              r.get("activation_rows_per_forward_p95"),
              r.get("activation_rows_per_forward_max"),
              r.get("activation_remainder_rows_p50"),
              r.get("activation_remainder_rows_max"),
              r.get("activation_forwards_in_peak_increase_band"),
              r.get("activation_chunks_per_chunked_forward"),
              r.get("activation_remainder_bands"),
              r.get("decode_cudagraph_replay_fraction")] for r in act],
        )  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-root", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--validate-attempt", type=Path)
    group.add_argument("--first-valid", type=Path)
    group.add_argument("--root", type=Path)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ao = load_b0(args.b0_root)
    plan = json.loads(args.plan.read_text())
    m, traces = manifest_for(ao, args.b0_root, plan)

    if args.validate_attempt:
        rec = validate(ao, args.validate_attempt, plan, m, traces)
        if args.write:
            with (args.validate_attempt / "validation.json").open("x") as f:
                json.dump(rec, f, indent=2, default=str)
        print(
            json.dumps({k: rec.get(k) for k in ("execution_valid", "reasons", "flags")})
        )
        sys.exit(0 if rec["execution_valid"] else 1)
    if args.first_valid:
        found = first_valid(ao, args.first_valid, plan, m, traces)
        if found:
            print(found)
        return
    if args.output is None:
        raise SystemExit("--root needs --output")
    args.output.mkdir(parents=False)
    rows = []
    for r in plan["runs"]:
        run_dir = run_dir_of(args.root, plan, r, m["seed"])
        found = first_valid(ao, run_dir, plan, m, traces)
        attempts = ao.attempts_of(run_dir)
        target = found or (attempts[-1] if attempts else None)
        if target is None:
            rec = {**r, "execution_valid": False, "reasons": ["no attempt"]}
        else:
            rec = validate(ao, target, plan, m, traces)
        rows.append(flat(rec))
    paired = paired_rows(rows) if plan["kind"] == "pilot" else []
    memory = memory_summary(rows)
    complete = all(r["execution_valid"] for r in rows)
    summary = {
        "plan": plan["plan"],
        "complete": complete,
        "runs": rows,
        "paired": paired,
        "memory": memory,
        "note": "single runs per arm; descriptive differences, not inference",
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str)
    )
    write_csv(args.output / "runs.csv", rows)
    if paired:
        write_csv(args.output / "paired.csv", paired)
    (args.output / "report.md").write_text(report(plan, rows, paired, memory))
    print(
        f"{plan['plan']}: {sum(r['execution_valid'] for r in rows)}/{len(rows)} valid"
    )
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
