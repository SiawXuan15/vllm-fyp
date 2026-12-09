#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Derive per-workload B0 reference QPS from all-at-once saturation runs.

Saturated throughput = successful requests / total benchmark duration
(first submission to last completion, including drain). No latency
acceptance criteria and no arrival-rate ratio are applied: every expected
arrival is at t=0, so an arrival interval is undefined.
"""

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import regex as re

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "workloads"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_bottlenecks import (  # noqa: E402
    config,
    delta,
    gpu_samples,
    metrics,
    ratio,
    worker,
)
from request_arrivals import generate_saturation_arrivals  # noqa: E402

PATTERN = re.compile(r"^(wl[12])-saturation-seed(\d+)-(rep\d+)$")
LOAD_FACTORS = (0.25, 0.5, 1, 2, 3, 4)


def percentiles(values, scale=1.0):
    values = [v * scale for v in values if v is not None]
    if not values:
        return None
    return {
        "p50": float(np.percentile(values, 50)),
        "p99": float(np.percentile(values, 99)),
        "max": float(max(values)),
    }


def prefix_hit_ratio(path, role):
    before = path / f"{role}-metrics-before.txt"
    after = path / f"{role}-metrics-after.txt"
    if not (before.exists() and after.exists()):
        return None
    before, after = metrics(before), metrics(after)
    return ratio(
        delta(before, after, "prefix_cache_hits_total"),
        delta(before, after, "prefix_cache_queries_total"),
    )


def bottleneck(path, run_config):
    """Observed queueing and utilization per worker; no classification."""
    gpu = {}
    if (path / "gpu-samples.csv").exists():
        gpu = gpu_samples(path / "gpu-samples.csv")
    observed = {}
    for role in ("prefill", "decode"):
        files = [
            f"{role}.log",
            f"{role}-metrics-before.txt",
            f"{role}-metrics-after.txt",
        ]
        if not all((path / f).exists() for f in files):
            observed[role] = None
            continue
        limit = int(run_config.get(f"{role.upper()}_MAX_NUM_SEQS", 0) or 0)
        data = worker(path, role, limit)
        samples = gpu.get(run_config.get(f"{role.upper()}_GPU", ""))
        observed[role] = {
            "gpu_util_mean_pct": samples["util_pct"]["mean"] if samples else None,
            "gpu_util_max_pct": samples["util_pct"]["max"] if samples else None,
            "gpu_memory_max_mib": samples["memory_mib"]["max"] if samples else None,
            "running_max": data["running"]["max"],
            "waiting_mean": data["waiting"]["mean"],
            "waiting_max": data["waiting"]["max"],
            "kv_usage_max_pct": data["kv_pct"]["max"],
            "samples_at_sequence_limit": data["samples_at_sequence_limit"],
            "preemptions": data["preemptions"],
            "kv_fetch_waiting_to_start_max": data["kv_fetch_waiting_to_start"]["max"],
            "queue_time_mean_s": data["request_queue_time_seconds_mean"],
            "prefill_time_mean_s": data["request_prefill_time_seconds_mean"],
            "decode_time_mean_s": data["request_decode_time_seconds_mean"],
            "nixl_xfer_time_mean_s": data["nixl_xfer_time_seconds_mean"],
            "log_samples": data["running"]["n"],
        }
    return observed


def analyze_run(path, workload, seed, rep, args, dataset, failed, cfg):
    expected_output_len = args.expected_output_len
    errors = []
    record = {
        "workload": workload,
        "seed": seed,
        "repetition": rep,
        "directory": path.name,
    }

    if seed != args.seed:
        errors.append(f"Seed {seed} != required seed {args.seed}")
    if path.name in failed:
        errors.append("Listed in failed-repetitions.txt")
    if not (path / "FINISHED").exists():
        errors.append("Missing FINISHED marker")
    if (path / "INCOMPLETE").exists():
        errors.append("INCOMPLETE marker present")
    if not (path / "result.json").exists() or not (path / "arrivals.json").exists():
        errors.append("Missing result.json or arrivals.json")
        record.update(valid=False, errors=errors)
        return record

    data = json.loads((path / "result.json").read_text())
    arrivals = json.loads((path / "arrivals.json").read_text())
    results = data["results"]

    if arrivals != generate_saturation_arrivals(dataset, args.seed):
        errors.append(f"Arrival trace does not match seed {args.seed} saturation order")
    record["arrivals_sha256"] = hashlib.sha256(
        (path / "arrivals.json").read_bytes()
    ).hexdigest()
    output_len = data["configuration"].get("output_len")
    if output_len != expected_output_len:
        errors.append(f"Configured output_len {output_len} != {expected_output_len}")
    if data["configuration"].get("limit") is not None:
        errors.append("Benchmark used --limit")

    total = len(results)
    if not total == data["total_requests"] == len(arrivals) == len(dataset):
        errors.append(
            f"Request count mismatch: results={total} "
            f"arrivals={len(arrivals)} dataset={len(dataset)}"
        )
    if sorted(r["request_index"] for r in results) != list(range(len(dataset))):
        errors.append("Results do not cover each dataset request exactly once")
    if any(r["expected_arrival"] != 0 for r in results):
        errors.append("Non-zero expected arrival time")

    successful = [r for r in results if r["success"]]
    if len(successful) != total:
        errors.append(f"{total - len(successful)} failed requests")
    wrong_len = sum(r.get("output_tokens") != expected_output_len for r in successful)
    if wrong_len:
        errors.append(f"{wrong_len} requests without {expected_output_len} tokens")

    duration = data["duration"]
    if not duration > 0:
        errors.append("Non-positive duration")
        duration = None

    sent = [r.get("request_sent") for r in results]
    send_lag = [s - r["actual_arrival"] for r, s in zip(results, sent) if s is not None]
    record.update(
        {
            "valid": not errors,
            "errors": errors,
            "total_requests": total,
            "successful_requests": len(successful),
            "duration_s": duration,
            "throughput_req_s": len(successful) / duration if duration else None,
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
            # Client-side submission: coroutine start (actual_arrival) and
            # request headers written (request_sent), relative to start.
            "dispatch_span_s": max(
                (r["actual_arrival"] for r in results), default=None
            ),
            "send_span_s": max((s for s in sent if s is not None), default=None),
            "requests_without_send_time": sum(s is None for s in sent),
            "send_lag_s": percentiles(send_lag),
            "ttft_ms": percentiles([r.get("ttft") for r in successful], 1000),
            "jct_ms": percentiles([r.get("jct") for r in successful], 1000),
            "prefill_prefix_hit_ratio": prefix_hit_ratio(path, "prefill"),
            "decode_prefix_hit_ratio": prefix_hit_ratio(path, "decode"),
            "observed_bottleneck_indicators": bottleneck(path, cfg),
        }
    )
    return record


def summarize(runs, required_reps):
    # Repetitions must replay one identical request order.
    traces = {r["arrivals_sha256"] for r in runs if "arrivals_sha256" in r}
    if len(traces) > 1:
        for r in runs:
            r["valid"] = False
            r["errors"].append("Arrival traces differ across repetitions")
    valid = [r for r in runs if r["valid"]]
    reps = sorted(r["repetition"] for r in valid)
    values = [r["throughput_req_s"] for r in valid]
    complete = bool(runs) and reps == sorted(required_reps) and len(valid) == len(runs)

    stats = None
    if values:
        stats = {
            "n": len(values),
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else None,
            "min": min(values),
            "max": max(values),
        }
    reference = stats["mean"] if complete else None
    return {
        "required_repetitions": sorted(required_reps),
        "valid_repetitions": reps,
        "arrivals_sha256": sorted(traces),
        "complete": complete,
        "throughput_req_s": stats,
        "reference_qps": reference,
        "benchmark_qps": (
            {f"{f:g}x": reference * f for f in LOAD_FACTORS}
            if reference is not None
            else None
        ),
        "runs": runs,
    }


def fmt(value, spec=".6g"):
    return "N/A" if value is None else format(value, spec)


def print_workload(workload, summary):
    print(f"\n=== {workload.upper()} saturation ===")
    print(
        f"{'Rep':>4} {'Valid':>6} {'Requests':>9} {'Duration s':>11} "
        f"{'Req/s':>10} {'Dispatch s':>11} {'Sent s':>8} {'Lag p99 s':>10} "
        f"{'P-hit':>6}"
    )
    for run in summary["runs"]:
        lag = run.get("send_lag_s")
        print(
            f"{run['repetition']:>4} {str(run['valid']):>6} "
            f"{run.get('successful_requests', 0):>4}/{run.get('total_requests', 0):<4} "
            f"{fmt(run.get('duration_s'), '.3f'):>11} "
            f"{fmt(run.get('throughput_req_s')):>10} "
            f"{fmt(run.get('dispatch_span_s'), '.3f'):>11} "
            f"{fmt(run.get('send_span_s'), '.3f'):>8} "
            f"{fmt(lag['p99'] if lag else None, '.3f'):>10} "
            f"{fmt(run.get('prefill_prefix_hit_ratio'), '.2f'):>6}"
        )
        for error in run["errors"]:
            print(f"    Invalid: {error}")

    print("Observed bottleneck indicators (per run; interpret, do not assume):")
    print(
        f"{'Rep':>4} {'Role':>8} {'GPU%':>6} {'Wait max':>9} {'Run max':>8} "
        f"{'@limit':>7} {'KV max%':>8} {'Preempt':>8} {'Fetch wait':>10} "
        f"{'Queue s':>8}"
    )
    for run in summary["runs"]:
        for role, d in (run.get("observed_bottleneck_indicators") or {}).items():
            if d is None:
                print(f"{run['repetition']:>4} {role:>8} (no worker logs/metrics)")
                continue
            print(
                f"{run['repetition']:>4} {role:>8} "
                f"{fmt(d['gpu_util_mean_pct'], '.1f'):>6} "
                f"{fmt(d['waiting_max'], '.0f'):>9} "
                f"{fmt(d['running_max'], '.0f'):>8} "
                f"{d['samples_at_sequence_limit']:>7} "
                f"{fmt(d['kv_usage_max_pct'], '.1f'):>8} "
                f"{fmt(d['preemptions'], '.0f'):>8} "
                f"{fmt(d['kv_fetch_waiting_to_start_max'], '.0f'):>10} "
                f"{fmt(d['queue_time_mean_s'], '.2f'):>8}"
            )

    stats = summary["throughput_req_s"]
    if stats:
        print(
            f"Throughput req/s over {stats['n']} valid run(s): "
            f"mean={fmt(stats['mean'])} std={fmt(stats['std'])} "
            f"min={fmt(stats['min'])} max={fmt(stats['max'])}"
        )
    if summary["reference_qps"] is None:
        print(
            "Reference QPS: NOT PUBLISHED (requires valid runs for exactly "
            f"{summary['required_repetitions']} in every required workload; "
            f"this workload valid {summary['valid_repetitions']})"
        )
    else:
        print(f"Reference QPS: {fmt(summary['reference_qps'])}")
        print(
            "Benchmark QPS: "
            + ", ".join(f"{k}={fmt(v)}" for k, v in summary["benchmark_qps"].items())
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-output-len", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--required-repetitions", nargs="+", default=["rep1", "rep2", "rep3"]
    )
    parser.add_argument("--required-workloads", nargs="+", default=["wl1", "wl2"])
    parser.add_argument(
        "--dataset-dir", type=Path, default=ROOT / "workloads" / "generated"
    )
    args = parser.parse_args()

    root = args.results_dir
    output = args.output or root / "saturation-summary.json"

    run_config = {}
    if (root / "config.env").exists():
        run_config = config(root / "config.env")
        if run_config.get("OUTPUT_LEN") != str(args.expected_output_len):
            raise SystemExit(
                f"config.env OUTPUT_LEN={run_config.get('OUTPUT_LEN')} "
                f"!= expected {args.expected_output_len}"
            )
        if run_config.get("SATURATION_SEED") != str(args.seed):
            raise SystemExit(
                f"config.env SATURATION_SEED={run_config.get('SATURATION_SEED')} "
                f"!= expected {args.seed}"
            )
    checksums = root / "dataset-checksums.txt"
    if not checksums.exists() or not all(
        line.endswith(": OK") for line in checksums.read_text().splitlines()
    ):
        raise SystemExit("Dataset checksum record missing or not all OK")
    failed = set()
    if (root / "failed-repetitions.txt").exists():
        failed = {
            line.split()[0]
            for line in (root / "failed-repetitions.txt").read_text().splitlines()
            if line.strip()
        }

    runs = {workload: [] for workload in args.required_workloads}
    datasets = {}
    for path in sorted(root.iterdir()):
        match = PATTERN.fullmatch(path.name)
        if not path.is_dir() or match is None:
            continue
        workload, seed, rep = match.group(1), int(match.group(2)), match.group(3)
        if workload not in datasets:
            datasets[workload] = json.loads(
                (args.dataset_dir / f"{workload}.json").read_text()
            )
        runs.setdefault(workload, []).append(
            analyze_run(
                path, workload, seed, rep, args, datasets[workload], failed, run_config
            )
        )

    summary = {
        "definition": (
            "throughput = successful requests / total benchmark duration "
            "(including drain); reference_qps = mean over required repetitions "
            "(identical seed-0 request order, servers restarted per repetition); "
            "values are unrounded"
        ),
        "std_definition": "sample standard deviation (n - 1)",
        "expected_output_len": args.expected_output_len,
        "seed": args.seed,
        "load_factors": list(LOAD_FACTORS),
        "config": run_config,
        "failed_repetitions": sorted(failed),
        "workloads": {},
    }
    for workload in sorted(runs):
        summary["workloads"][workload] = summarize(
            sorted(runs[workload], key=lambda r: int(r["repetition"][3:])),
            args.required_repetitions,
        )
    summary["complete"] = not failed and all(
        w["complete"] for w in summary["workloads"].values()
    )
    if not summary["complete"]:
        # Any failed required repetition withholds every reference grid.
        for w in summary["workloads"].values():
            w["reference_qps"] = w["benchmark_qps"] = None
    for workload, w in summary["workloads"].items():
        print_workload(workload, w)
    if failed:
        print(f"\nFailed repetitions: {', '.join(sorted(failed))}")

    # Exclusive create: never overwrite an earlier summary.
    with open(output, "x") as f:
        json.dump(summary, f, indent=2)
    print(f"\nComplete: {summary['complete']}")
    print(f"Summary saved to: {output}")

    if not summary["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
