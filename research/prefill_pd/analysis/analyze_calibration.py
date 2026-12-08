# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import json
from pathlib import Path

import numpy as np
import regex as re


def metric_stats(results, metric):
    values = [r[metric] * 1000 for r in results if r.get(metric) is not None]

    if not values:
        return None

    return {
        "mean": float(np.mean(values)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
    }


def analyze_condition(directory):
    match = re.fullmatch(
        r"(wl1|wl2)-qps([\d.]+)-seed(\d+)",
        directory.name,
    )

    if match is None:
        return None

    workload, qps, seed = match.groups()

    if not (directory / "FINISHED").exists():
        print(f"Skipping incomplete condition: {directory.name}")
        return None

    with open(directory / "result.json") as f:
        data = json.load(f)

    with open(directory / "arrivals.json") as f:
        arrivals = json.load(f)

    results = data["results"]
    successful = [r for r in results if r["success"]]

    total = len(results)
    completed = len(successful)
    failed = total - completed
    duration = data["duration"]

    if total != len(arrivals):
        raise ValueError(f"Request count mismatch: {directory.name}")

    arrival_times = [r["actual_arrival"] for r in results]

    arrival_span = max(arrival_times) - min(arrival_times) if arrival_times else 0

    realized_qps = (total - 1) / arrival_span if arrival_span > 0 else None

    throughput = completed / duration if duration > 0 else 0

    throughput_ratio = throughput / realized_qps if realized_qps else None

    drain_time = max(0, duration - max(arrival_times)) if arrival_times else None

    events = []

    for request in successful:
        start = request["actual_arrival"]
        end = start + request["jct"]

        events.append((start, 1))
        events.append((end, -1))

    outstanding = 0
    peak_outstanding = 0

    for _, change in sorted(events):
        outstanding += change
        peak_outstanding = max(peak_outstanding, outstanding)

    return {
        "workload": workload,
        "target_qps": float(qps),
        "seed": int(seed),
        "total_requests": total,
        "successful_requests": completed,
        "failed_requests": failed,
        "success_rate": completed / total if total else 0,
        "duration": duration,
        "realized_qps": realized_qps,
        "throughput": throughput,
        "throughput_ratio": throughput_ratio,
        "drain_time": drain_time,
        "peak_outstanding_successful": peak_outstanding,
        "ttft": metric_stats(successful, "ttft"),
        "tpot": metric_stats(successful, "tpot"),
        "jct": metric_stats(successful, "jct"),
        "input_token_throughput": (
            sum(r["input_tokens"] for r in successful) / duration if duration > 0 else 0
        ),
        "output_token_throughput": (
            sum(r["output_tokens"] for r in successful) / duration
            if duration > 0
            else 0
        ),
    }


def select_reference(
    conditions,
    min_throughput_ratio,
    max_ttft_ratio,
    max_tpot_ratio,
):
    conditions = sorted(
        conditions,
        key=lambda r: r["target_qps"],
    )

    if not conditions:
        return None

    baseline = conditions[0]

    if (
        baseline["success_rate"] != 1.0
        or baseline["ttft"] is None
        or baseline["tpot"] is None
    ):
        return None

    baseline_ttft = baseline["ttft"]["p95"]
    baseline_tpot = baseline["tpot"]["p95"]

    if baseline_ttft <= 0 or baseline_tpot <= 0:
        return None

    accepted = []

    for condition in conditions:
        reasons = []

        if condition["success_rate"] != 1.0:
            reasons.append("Request failures")

        ratio = condition["throughput_ratio"]

        if ratio is None or ratio < min_throughput_ratio:
            reasons.append("Low achieved throughput")

        ttft = condition["ttft"]
        tpot = condition["tpot"]

        if ttft is None:
            reasons.append("Missing TTFT")
        elif ttft["p95"] > baseline_ttft * max_ttft_ratio:
            reasons.append("Excessive P95 TTFT")

        if tpot is None:
            reasons.append("Missing TPOT")
        elif tpot["p95"] > baseline_tpot * max_tpot_ratio:
            reasons.append("Excessive P95 TPOT")

        condition["accepted"] = not reasons
        condition["rejection_reasons"] = reasons

        if condition["accepted"]:
            accepted.append(condition)

    if not accepted:
        return None

    return max(r["target_qps"] for r in accepted)


def format_value(value):
    return f"{value:.3f}" if value is not None else "N/A"


def print_summary(conditions):
    print(
        f"{'QPS':>8} "
        f"{'Actual':>8} "
        f"{'Throughput':>12} "
        f"{'Success%':>9} "
        f"{'P95 TTFT':>12} "
        f"{'P95 TPOT':>12} "
        f"{'Accepted':>10}"
    )

    for condition in conditions:
        ttft = condition["ttft"]
        tpot = condition["tpot"]

        print(
            f"{condition['target_qps']:>8g} "
            f"{format_value(condition['realized_qps']):>8} "
            f"{condition['throughput']:>12.3f} "
            f"{condition['success_rate'] * 100:>9.2f} "
            f"{format_value(ttft['p95'] if ttft else None):>12} "
            f"{format_value(tpot['p95'] if tpot else None):>12} "
            f"{str(condition.get('accepted', 'N/A')):>10}"
        )

        for reason in condition.get("rejection_reasons", []):
            print(f"    Rejected: {reason}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--results-dir", required=True)
    parser.add_argument(
        "--min-throughput-ratio",
        type=float,
        default=0.90,
    )
    parser.add_argument(
        "--max-ttft-ratio",
        type=float,
        default=2.0,
    )
    parser.add_argument(
        "--max-tpot-ratio",
        type=float,
        default=1.2,
    )

    args = parser.parse_args()

    root = Path(args.results_dir)

    conditions = []

    for directory in sorted(root.iterdir()):
        if directory.is_dir():
            result = analyze_condition(directory)

            if result is not None:
                conditions.append(result)

    if not conditions:
        raise SystemExit("No completed calibration results")

    summary = {}

    for workload in ("wl1", "wl2"):
        selected = sorted(
            [r for r in conditions if r["workload"] == workload],
            key=lambda r: r["target_qps"],
        )

        seeds = {r["seed"] for r in selected}

        if len(seeds) > 1:
            raise ValueError("Initial calibration expects one seed per workload")

        reference = select_reference(
            selected,
            args.min_throughput_ratio,
            args.max_ttft_ratio,
            args.max_tpot_ratio,
        )

        print(f"\n=== {workload.upper()} ===")
        print("Latency units: milliseconds")

        print_summary(selected)

        print(f"\nCandidate reference QPS: {reference}")

        if reference is not None:
            rates = [reference * factor for factor in (0.25, 0.5, 1, 2, 3, 4)]
        else:
            rates = []

        summary[workload] = {
            "candidate_reference_qps": reference,
            "proposed_benchmark_qps": rates,
            "conditions": selected,
        }

    summary["criteria"] = {
        "min_throughput_ratio": args.min_throughput_ratio,
        "max_ttft_ratio": args.max_ttft_ratio,
        "max_tpot_ratio": args.max_tpot_ratio,
        "required_success_rate": 1.0,
    }

    output = root / "calibration-summary.json"

    with open(output, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSummary saved to: {output}")


if __name__ == "__main__":
    main()
