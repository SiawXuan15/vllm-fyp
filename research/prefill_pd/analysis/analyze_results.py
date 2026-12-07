# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import json

import numpy as np


def analyze_metric(results, metric):
    values = [r[metric] * 1000 for r in results if r.get(metric) is not None]

    if not values:
        print(f"\n{metric.upper()}: No valid measurements")
        return

    print(f"\n--- {metric.upper()} (ms) ---")
    print(f"Samples: {len(values)}")
    print(f"Mean: {np.mean(values):.2f}")
    print(f"P50:  {np.percentile(values, 50):.2f}")
    print(f"P95:  {np.percentile(values, 95):.2f}")
    print(f"P99:  {np.percentile(values, 99):.2f}")
    print(f"Min:  {np.min(values):.2f}")
    print(f"Max:  {np.max(values):.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True)
    args = parser.parse_args()

    with open(args.results) as f:
        data = json.load(f)

    results = data["results"]

    successful = [r for r in results if r["success"]]

    total = len(results)
    failed = total - len(successful)
    duration = data["duration"]

    print("=== Benchmark Analysis ===")
    print(f"Total requests: {total}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {failed}")

    if total:
        print(f"Failure rate: {failed / total * 100:.2f}%")

    print(f"Duration: {duration:.3f}s")

    for metric in ["ttft", "tpot", "jct"]:
        analyze_metric(successful, metric)

    print("\n--- Throughput ---")

    if duration > 0:
        print(f"Request throughput: {len(successful) / duration:.2f} req/s")

        token_counts = [r.get("output_tokens") for r in successful]

        if token_counts and all(count is not None for count in token_counts):
            output_tokens = sum(token_counts)

            print(f"Total output tokens: {output_tokens}")
            print(f"Output token throughput: {output_tokens / duration:.2f} tokens/s")
        else:
            print("Output token throughput: Unavailable")


if __name__ == "__main__":
    main()
