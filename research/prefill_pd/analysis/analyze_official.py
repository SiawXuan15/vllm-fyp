#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate and summarize the official B0 benchmark campaign.

Execution validity (was the run carried out as specified?) is separate from
request success (did every request complete?). An execution-valid run with
request failures is a legitimate result. Each run identity uses its first
execution-valid attempt; every attempt is preserved and reported.

Modes:
  --preflight          check manifest, traces, code and datasets; print plan
  --first-valid DIR    print the first execution-valid attempt of a run
  --validate-attempt   validate one attempt; optionally write validation.json
  --campaign-root      campaign report (JSON + CSV, never overwritten)
"""

import argparse
import csv
import hashlib
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import regex as re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_bottlenecks import (  # noqa: E402
    config,
    delta,
    gpu_samples,
    metrics,
    worker,
)
from error_classification import classify_attempt  # noqa: E402

ATTEMPT = re.compile(r"^attempt-(\d+)-(.+)$")
COMMIT = re.compile(r"^[0-9a-f]{40}$")
CACHE_INFO = re.compile(r"^vllm:cache_config_info\{(.*)\}", re.M)
LABEL = re.compile(r'(\w+)="([^"]*)"')
DISPATCH_LAG_LIMIT_S = 1.0
METRICS = ("ttft", "tpot", "jct")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path):
    manifest = json.loads(Path(path).read_text())
    manifest["_by_id"] = {c["id"]: c for c in manifest["conditions"]}
    return manifest


def run_id(condition_id, manifest, repetition):
    return f"{condition_id}-seed{manifest['seed']}-{repetition}"


def expected_runs(manifest):
    return [
        (run_id(cid, manifest, rep), cid, rep)
        for rep in manifest["repetitions"]
        for cid in manifest["run_order"][rep]["conditions"]
    ]


# --------------------------------------------------------------------------
# Preflight
# --------------------------------------------------------------------------


def preflight(manifest, root, repetition, runs):
    problems = []
    if repetition not in manifest["repetitions"]:
        problems.append(f"repetition {repetition} not in manifest")
    for rel, digest in manifest["code_sha256"].items():
        if sha256_file(root / rel) != digest:
            problems.append(f"{rel} differs from the manifest (client/generator drift)")
    for workload, d in manifest["datasets"].items():
        path = root / "workloads" / "generated" / f"{workload}.json"
        if not path.exists() or sha256_file(path) != d["sha256"]:
            problems.append(f"dataset {workload} missing or checksum mismatch")
    for c in manifest["conditions"]:
        path = root / c["trace"]
        if not path.exists():
            problems.append(f"missing trace {c['trace']}")
        elif sha256_file(path) != c["trace_sha256"]:
            problems.append(f"trace {c['trace']} checksum mismatch")
    unknown = [r for r in runs if r not in manifest["_by_id"]]
    if unknown:
        problems.append(f"unknown condition IDs in RUNS: {unknown}")
    if problems:
        for p in problems:
            print(f"PREFLIGHT FAILED: {p}", file=sys.stderr)
        raise SystemExit(1)
    order = manifest["run_order"][repetition]["conditions"]
    for cid in order:
        if runs and cid not in runs:
            continue
        c = manifest["_by_id"][cid]
        print("\t".join([cid, c["workload"], c["trace"], str(c["requests"])]))


# --------------------------------------------------------------------------
# Attempt validation and metrics
# --------------------------------------------------------------------------


def percentiles(values):
    values = [v * 1000 for v in values if v is not None]
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    return {
        "n": len(values),
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def kv_capacity(path):
    if not path.exists():
        return None
    match = CACHE_INFO.search(path.read_text())
    if match is None:
        return None
    labels = dict(LABEL.findall(match.group(1)))

    def num(key):
        try:
            return float(labels[key])
        except (KeyError, ValueError):
            return None

    blocks, block_size = num("num_gpu_blocks"), num("block_size")
    return {
        "num_gpu_blocks": blocks,
        "block_size": block_size,
        "kv_tokens": blocks * block_size if blocks and block_size else None,
        "kv_cache_max_concurrency": num("kv_cache_max_concurrency"),
        "gpu_memory_utilization": labels.get("gpu_memory_utilization"),
    }


def worker_metrics(attempt, role, cfg, gpu):
    files = [f"{role}.log", f"{role}-metrics-before.txt", f"{role}-metrics-after.txt"]
    if not all((attempt / f).exists() for f in files):
        return None
    limit = int(cfg.get(f"{role.upper()}_MAX_NUM_SEQS", 0) or 0)
    d = worker(attempt, role, limit)
    before = metrics(attempt / f"{role}-metrics-before.txt")
    after = metrics(attempt / f"{role}-metrics-after.txt")
    samples = gpu.get(cfg.get(f"{role.upper()}_GPU", ""))
    return {
        "kv_capacity": kv_capacity(attempt / f"{role}-metrics-before.txt"),
        "gpu_util_mean_pct": samples["util_pct"]["mean"] if samples else None,
        "gpu_util_max_pct": samples["util_pct"]["max"] if samples else None,
        "gpu_memory_mean_mib": samples["memory_mib"]["mean"] if samples else None,
        "gpu_memory_max_mib": samples["memory_mib"]["max"] if samples else None,
        "kv_usage_mean_pct": d["kv_pct"]["mean"],
        "kv_usage_max_pct": d["kv_pct"]["max"],
        "running_max": d["running"]["max"],
        "waiting_mean": d["waiting"]["mean"],
        "waiting_max": d["waiting"]["max"],
        "samples_at_sequence_limit": d["samples_at_sequence_limit"],
        "log_samples": d["running"]["n"],
        "preemptions": d["preemptions"],
        "queue_time_mean_s": d["request_queue_time_seconds_mean"],
        "prefill_time_mean_s": d["request_prefill_time_seconds_mean"],
        "decode_time_mean_s": d["request_decode_time_seconds_mean"],
        "local_prefix_hit_ratio": d["local_prefix_hit_ratio"],
        "external_prefix_hit_ratio": d["external_prefix_hit_ratio"],
        "prefix_cache_queries": delta(before, after, "prefix_cache_queries_total"),
        "prefix_cache_hits": delta(before, after, "prefix_cache_hits_total"),
        "kv_fetch_waiting_to_start_max": d["kv_fetch_waiting_to_start"]["max"],
        "nixl_transfers": d["nixl_transfers"],
        "nixl_bytes": d["nixl_bytes"],
        "nixl_failed": d["nixl_failed"],
        "nixl_failed_notifications": delta(
            before, after, "nixl_num_failed_notifications_total"
        ),
        "nixl_expired": d["nixl_expired"],
        "nixl_late_notifications": d["nixl_late_notifications"],
        "nixl_xfer_time_mean_s": d["nixl_xfer_time_seconds_mean"],
    }


def frozen_config_problems(cfg, manifest):
    b0 = manifest["b0_config"]
    expected = {
        "OUTPUT_LEN": str(manifest["output_len"]),
        "WARMUP_OUTPUT_LEN": str(manifest["warmup"]["max_tokens"]),
        "PREFILL_MAX_NUM_SEQS": str(b0["prefill_max_num_seqs"]),
        "DECODE_MAX_NUM_SEQS": str(b0["decode_max_num_seqs"]),
        "MAX_BATCHED_TOKENS": str(b0["max_num_batched_tokens"]),
        "MAX_MODEL_LEN": str(b0["max_model_len"]),
        "GPU_MEMORY_UTILIZATION": b0["gpu_memory_utilization"],
        "DTYPE": b0["dtype"],
        "BASELINE_COMMIT": b0["baseline_commit"],
    }
    return [
        f"config {k}={cfg.get(k)!r}, expected {v!r}"
        for k, v in expected.items()
        if cfg.get(k) != v
    ]


def compiled_mode_problems(attempt):
    problems = []
    for role in ("prefill", "decode"):
        log = attempt / f"{role}.log"
        text = log.read_text(errors="replace") if log.exists() else ""
        if "enforce_eager=True" in text:
            problems.append(f"{role} ran with enforce_eager=True")
        elif "enforce_eager=False" not in text:
            problems.append(f"{role} log does not confirm enforce_eager=False")
    return problems


def proxy_config_problems(attempt, manifest):
    expected = manifest["b0_config"].get("proxy_keepalive_expiry_s")
    if expected is None:
        return []
    log = attempt / "proxy.log"
    for line in log.read_text(errors="replace").splitlines() if log.exists() else []:
        if line.startswith("PD_PROXY_CONFIG "):
            found = json.loads(line[len("PD_PROXY_CONFIG ") :])
            if found.get("keepalive_expiry_s") != expected:
                return [f"proxy keepalive_expiry_s={found.get('keepalive_expiry_s')}"]
            return []
    return ["proxy log does not confirm the research proxy configuration"]


def validate_attempt(attempt, manifest, expected_commit, traces):
    attempt = Path(attempt)
    reasons = []
    record = {"attempt": attempt.name, "path": str(attempt)}

    meta_path = attempt / "attempt.json"
    if not meta_path.exists():
        record.update(execution_valid=False, reasons=["missing attempt.json"])
        return record
    meta = json.loads(meta_path.read_text())
    record.update(
        {k: meta.get(k) for k in ("run_id", "condition", "repetition", "job_id")}
    )
    cond = manifest["_by_id"].get(meta.get("condition"))
    if cond is None or meta.get("repetition") not in manifest["repetitions"]:
        record.update(
            execution_valid=False, reasons=["condition/repetition not in manifest"]
        )
        return record
    if attempt.parent.name != run_id(cond["id"], manifest, meta["repetition"]):
        reasons.append("attempt is filed under the wrong run identity")

    if not (attempt / "FINISHED").exists():
        reasons.append("missing FINISHED marker")
    if (attempt / "INCOMPLETE").exists():
        reasons.append("INCOMPLETE marker present")
    rc_file = attempt / "benchmark-exit-code.txt"
    if not rc_file.exists() or rc_file.read_text().strip() != "0":
        reasons.append("benchmark did not exit 0")

    commit_file = attempt / "git-commit.txt"
    commit = commit_file.read_text().strip() if commit_file.exists() else None
    record["commit"] = commit
    if commit != expected_commit:
        reasons.append(f"commit {commit} != expected {expected_commit}")
    status = attempt / "git-status.txt"
    if not status.exists() or status.read_text().strip():
        reasons.append("tracked working tree was not clean")

    cfg = config(attempt / "config.env") if (attempt / "config.env").exists() else {}
    reasons += frozen_config_problems(cfg, manifest)
    checksums = attempt / "dataset-checksums.txt"
    if not checksums.exists() or not all(
        line.endswith(": OK") for line in checksums.read_text().splitlines() if line
    ):
        reasons.append("dataset checksum record missing or not all OK")
    code = attempt / "code-sha256.json"
    if not code.exists() or json.loads(code.read_text()) != manifest["code_sha256"]:
        reasons.append("benchmark client/generator differs from the manifest")

    arrivals = attempt / "arrivals.json"
    if not arrivals.exists() or sha256_file(arrivals) != cond["trace_sha256"]:
        reasons.append("arrival trace differs from the frozen trace")

    warm = attempt / "warmup.json"
    try:
        warm_ok = (
            json.loads(warm.read_text())["usage"]["completion_tokens"]
            == (manifest["warmup"]["max_tokens"])
        )
    except (OSError, ValueError, KeyError, TypeError):
        warm_ok = False
    if not warm_ok:
        reasons.append("warm-up missing or not 128 tokens")
    for name in (
        "prefill-metrics-before.txt",
        "prefill-metrics-after.txt",
        "decode-metrics-before.txt",
        "decode-metrics-after.txt",
        "gpu-state-before-start.csv",
        "gpu-state-after-cleanup.csv",
    ):
        if not (attempt / name).exists():
            reasons.append(f"missing {name}")
    reasons += compiled_mode_problems(attempt)
    reasons += proxy_config_problems(attempt, manifest)

    result_path = attempt / "result.json"
    if not result_path.exists():
        reasons.append("missing result.json")
        record.update(execution_valid=not reasons, reasons=reasons)
        return record
    data = json.loads(result_path.read_text())
    results = data["results"]
    n = cond["requests"]
    if data["configuration"].get("output_len") != manifest["output_len"]:
        reasons.append("configured output length differs")
    if data["configuration"].get("limit") is not None:
        reasons.append("benchmark used --limit")
    if not len(results) == data["total_requests"] == n:
        reasons.append(f"request count {len(results)} != {n}")
    if sorted(r["request_index"] for r in results) != list(range(n)):
        reasons.append("results do not cover each request exactly once")
    trace = traces[cond["id"]]
    expected_times = {a["request_index"]: a["arrival_time"] for a in trace}
    if any(
        expected_times.get(r["request_index"]) != r["expected_arrival"] for r in results
    ):
        reasons.append("expected arrival times differ from the frozen trace")
    if not data["duration"] > 0:
        reasons.append("non-positive duration")

    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]
    if any(r.get("output_tokens") != manifest["output_len"] for r in successful):
        reasons.append("successful request without the configured output length")

    duration = data["duration"] if data["duration"] > 0 else None
    actual = sorted(r["actual_arrival"] for r in results)
    lag = [
        r["request_sent"] - r["actual_arrival"]
        for r in results
        if r.get("request_sent") is not None
    ]
    lag_p99 = float(np.percentile(lag, 99)) if lag else None
    dispatch_span = actual[-1] - actual[0] if actual else None
    gpu = (
        gpu_samples(attempt / "gpu-samples.csv")
        if (attempt / "gpu-samples.csv").exists()
        else {}
    )
    roles = {
        role: worker_metrics(attempt, role, cfg, gpu) for role in ("prefill", "decode")
    }

    classification = classify_attempt(attempt, [r.get("error") for r in failed])
    flags = []
    if failed:
        flags.append("request_failures")
    if lag_p99 is not None and lag_p99 > DISPATCH_LAG_LIMIT_S:
        flags.append("client_limited")
    flags += classification["classes"]

    record.update(
        {
            "execution_valid": not reasons,
            "reasons": reasons,
            "flags": flags,
            "workload": cond["workload"],
            "load_label": cond["load_label"],
            "offered_qps": cond["offered_qps"],
            "trace_realized_qps": cond["trace_realized_qps"],
            "dispatch_qps": (n - 1) / dispatch_span if dispatch_span else None,
            "achieved_throughput_req_s": len(successful) / duration
            if duration
            else None,
            "total_requests": len(results),
            "successful_requests": len(successful),
            "failed_requests": len(failed),
            "completion_rate": len(successful) / len(results) if results else None,
            "failure_reasons": dict(
                Counter(str(r.get("error", ""))[:160] for r in failed).most_common(5)
            ),
            "duration_s": data["duration"],
            "start_unix": data.get("start_unix"),
            "dispatch_lag_p99_s": lag_p99,
            "input_token_throughput": (
                sum(r["input_tokens"] for r in successful) / duration
                if duration
                else None
            ),
            "output_token_throughput": (
                sum(r["output_tokens"] for r in successful) / duration
                if duration
                else None
            ),
            # Latency over successful requests only; n is the sample count.
            **{f"{m}_ms": percentiles([r.get(m) for r in successful]) for m in METRICS},
            "workers": roles,
            "failure_classification": classification,
        }
    )
    return record


def attempts_of(run_dir):
    found = []
    for path in run_dir.iterdir() if run_dir.exists() else []:
        match = ATTEMPT.fullmatch(path.name)
        if path.is_dir() and match:
            found.append((int(match.group(1)), path))
    return [p for _, p in sorted(found)]


def load_traces(manifest, root):
    return {
        c["id"]: json.loads((root / c["trace"]).read_text())
        for c in manifest["conditions"]
    }


def first_valid(run_dir, manifest, expected_commit, traces):
    for attempt in attempts_of(run_dir):
        if validate_attempt(attempt, manifest, expected_commit, traces)[
            "execution_valid"
        ]:
            return attempt
    return None


# --------------------------------------------------------------------------
# Campaign report
# --------------------------------------------------------------------------


def stat(values):
    values = [v for v in values if v is not None]
    return {
        "n": len(values),
        "mean": statistics.mean(values) if values else None,
        "std": statistics.stdev(values) if len(values) > 1 else None,
        "min": min(values, default=None),
        "max": max(values, default=None),
    }


def flat(record):
    row = {
        k: record.get(k)
        for k in (
            "run_id",
            "attempt",
            "execution_valid",
            "workload",
            "load_label",
            "repetition",
            "offered_qps",
            "trace_realized_qps",
            "dispatch_qps",
            "achieved_throughput_req_s",
            "total_requests",
            "successful_requests",
            "failed_requests",
            "completion_rate",
            "duration_s",
            "dispatch_lag_p99_s",
        )
    }
    for m in METRICS:
        for k, v in (record.get(f"{m}_ms") or {}).items():
            row[f"{m}_{k}" + ("" if k == "n" else "_ms")] = v
    for role, w in (record.get("workers") or {}).items():
        for k in (
            "gpu_util_mean_pct",
            "gpu_memory_max_mib",
            "kv_usage_max_pct",
            "waiting_max",
            "preemptions",
            "local_prefix_hit_ratio",
            "nixl_failed",
            "nixl_xfer_time_mean_s",
        ):
            row[f"{role}_{k}"] = (w or {}).get(k)
        row[f"{role}_kv_tokens"] = ((w or {}).get("kv_capacity") or {}).get("kv_tokens")
    fc = record.get("failure_classification") or {}
    row["proxy_transport_errors"] = (fc.get("proxy") or {}).get("transport")
    row["proxy_decode_leg_errors"] = (fc.get("proxy") or {}).get("decode_total")
    row["kv_expired_requests"] = (fc.get("kv_lease_expiry") or {}).get(
        "expired_requests"
    )
    row["nixl_transfer_failures"] = (fc.get("nixl_transfer_failures") or {}).get(
        "total"
    )
    row["client_error_categories"] = json.dumps(fc.get("client_errors") or {})
    row["flags"] = ";".join(record.get("flags", []))
    row["reasons"] = ";".join(record.get("reasons", []))
    return row


def flat_condition(entry):
    row = {}
    for key, value in entry.items():
        if isinstance(value, dict):
            row[f"{key}_mean"] = value["mean"]
            row[f"{key}_std"] = value["std"]
        elif isinstance(value, list):
            row[key] = ";".join(map(str, value))
        else:
            row[key] = value
    return row


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_exclusive(path, text):
    with open(path, "x") as f:
        f.write(text)


def campaign(root_dir, manifest, expected_commit, traces):
    runs_dir = root_dir / "runs"
    expected = expected_runs(manifest)
    expected_ids = {r for r, _, _ in expected}
    runs = []
    for rid, cid, rep in expected:
        attempts = []
        selected = None
        for path in attempts_of(runs_dir / rid):
            rec = validate_attempt(path, manifest, expected_commit, traces)
            rec["repetition"] = rep
            if rec["execution_valid"] and selected is None:
                selected = rec
                rec["status"] = "selected"
            elif rec["execution_valid"]:
                rec["status"] = "valid-not-selected"
            else:
                rec["status"] = "execution-invalid"
            attempts.append(rec)
        runs.append(
            {
                "run_id": rid,
                "condition": cid,
                "repetition": rep,
                "selected_attempt": selected["attempt"] if selected else None,
                "selected": selected,
                "attempts": [
                    {
                        k: a.get(k)
                        for k in ("attempt", "status", "reasons", "flags", "job_id")
                    }
                    for a in attempts
                ],
            }
        )
    unexpected = (
        sorted(
            p.name
            for p in runs_dir.iterdir()
            if p.is_dir() and p.name not in expected_ids
        )
        if runs_dir.exists()
        else []
    )

    selected = [r["selected"] for r in runs if r["selected"]]
    complete = len(selected) == len(expected)
    conditions = []
    for c in manifest["conditions"]:
        reps = [s for s in selected if s["run_id"].startswith(c["id"] + "-")]
        entry = {
            "condition": c["id"],
            "workload": c["workload"],
            "load_label": c["load_label"],
            "offered_qps": c["offered_qps"],
            "trace_realized_qps": c["trace_realized_qps"],
            "repetitions_selected": len(reps),
            "complete": len(reps) == len(manifest["repetitions"]),
            "all_requests_succeeded": bool(reps)
            and all(s["completion_rate"] == 1.0 for s in reps),
            "dispatch_qps": stat([s["dispatch_qps"] for s in reps]),
            "achieved_throughput_req_s": stat(
                [s["achieved_throughput_req_s"] for s in reps]
            ),
            "completion_rate": stat([s["completion_rate"] for s in reps]),
        }
        for m in METRICS:
            for k in ("mean", "p50", "p95", "p99"):
                entry[f"{m}_{k}_ms"] = stat([(s[f"{m}_ms"] or {}).get(k) for s in reps])
            entry[f"{m}_samples"] = [(s[f"{m}_ms"] or {}).get("n") for s in reps]
        conditions.append(entry)

    summary = {
        "campaign": manifest["campaign"],
        "expected_commit": expected_commit,
        "complete": complete,
        "runs_selected": len(selected),
        "runs_expected": len(expected),
        "missing_runs": [r["run_id"] for r in runs if not r["selected"]],
        # Completeness and request success are separate properties.
        "all_requests_succeeded": complete
        and all(s["completion_rate"] == 1.0 for s in selected),
        "runs_with_request_failures": [
            s["run_id"] for s in selected if s["failed_requests"]
        ],
        "unexpected_run_directories": unexpected,
        "selection_rule": "first execution-valid attempt by attempt number",
        "latency_definition": "over successful requests; n reported per metric",
        "conditions": conditions,
        "runs": runs,
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "configs/official-conditions.json"
    )
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--expected-commit")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--first-valid", type=Path, metavar="RUN_DIR")
    mode.add_argument("--validate-attempt", type=Path, metavar="ATTEMPT_DIR")
    mode.add_argument("--campaign-root", type=Path)
    parser.add_argument("--repetition")
    parser.add_argument("--runs", nargs="*", default=[])
    parser.add_argument("--write", action="store_true", help="write validation.json")
    parser.add_argument(
        "--output", type=Path, help="campaign JSON (CSV files alongside)"
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    manifest = load_manifest(args.manifest)
    if args.preflight:
        if not args.repetition:
            parser.error("--preflight requires --repetition")
        preflight(manifest, root, args.repetition, args.runs)
        return

    if not args.expected_commit or not COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full 40-character commit hash")
    traces = load_traces(manifest, root)

    if args.first_valid:
        found = first_valid(args.first_valid, manifest, args.expected_commit, traces)
        if found:
            print(found)
        return

    if args.validate_attempt:
        rec = validate_attempt(
            args.validate_attempt, manifest, args.expected_commit, traces
        )
        text = json.dumps(rec, indent=2) + "\n"
        if args.write:
            write_exclusive(args.validate_attempt / "validation.json", text)
        status = "EXECUTION-VALID" if rec["execution_valid"] else "EXECUTION-INVALID"
        print(f"{status} {args.validate_attempt}")
        for reason in rec.get("reasons", []):
            print(f"  reason: {reason}")
        if rec.get("execution_valid"):
            print(
                f"  completion={rec['completion_rate']:.4f} "
                f"({rec['successful_requests']}/{rec['total_requests']}) "
                f"throughput={rec['achieved_throughput_req_s']:.6g} req/s "
                f"flags={','.join(rec['flags']) or 'none'}"
            )
        raise SystemExit(0 if rec["execution_valid"] else 1)

    marker = args.campaign_root / "campaign.json"
    found = json.loads(marker.read_text()).get("campaign") if marker.exists() else None
    if found != manifest["campaign"]:
        raise SystemExit(
            f"Campaign root belongs to {found!r}, not {manifest['campaign']!r}"
        )
    summary = campaign(args.campaign_root, manifest, args.expected_commit, traces)
    output = args.output or args.campaign_root / "official-summary.json"
    write_exclusive(output, json.dumps(summary, indent=2) + "\n")
    rows = [
        flat({**r["selected"], "repetition": r["repetition"]})
        for r in summary["runs"]
        if r["selected"]
    ]
    write_csv(output.with_name(output.stem + "-runs.csv"), rows)
    write_csv(
        output.with_name(output.stem + "-conditions.csv"),
        [flat_condition(c) for c in summary["conditions"]],
    )
    print(
        f"Campaign {summary['campaign']}: {summary['runs_selected']}/"
        f"{summary['runs_expected']} runs with an execution-valid attempt; "
        f"complete={summary['complete']}; "
        f"all_requests_succeeded={summary['all_requests_succeeded']}"
    )
    for run in summary["runs"]:
        sel = run["selected"]
        if sel is None:
            print(
                f"  MISSING  {run['run_id']} "
                f"({len(run['attempts'])} invalid attempt(s))"
            )
            continue
        others = len(run["attempts"]) - 1
        print(
            f"  {run['run_id']:<22} {sel['attempt']:<24} "
            f"completion={sel['completion_rate']:.4f} "
            f"thr={sel['achieved_throughput_req_s']:.6g} "
            f"ttft_p99={fmt(sel['ttft_ms']['p99'])}ms "
            f"(n={sel['ttft_ms']['n']})"
            + (f" [+{others} other attempt(s)]" if others else "")
            + (f" flags={','.join(sel['flags'])}" if sel["flags"] else "")
        )
    print(f"Summary saved to: {output}")
    if not summary["complete"] and not args.allow_incomplete:
        raise SystemExit(1)


def fmt(value):
    return "N/A" if value is None else format(value, ".6g")


if __name__ == "__main__":
    main()
