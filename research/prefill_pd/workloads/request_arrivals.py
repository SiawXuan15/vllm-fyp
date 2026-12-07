# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np


def generate_arrivals(dataset, qps, seed=0, intra_delay=0.1):
    if qps <= 0:
        raise ValueError("QPS must be positive")

    # Reproduce seeded request shuffling.
    requests = list(enumerate(dataset))
    random.Random(seed).shuffle(requests)

    # Group requests belonging to the same user.
    user_groups = defaultdict(list)

    for index, request in requests:
        user_groups[request["id"]].append(index)

    if not user_groups:
        raise ValueError("Dataset is empty")

    # Calculate the user arrival rate.
    avg_requests = len(dataset) / len(user_groups)
    user_rate = qps / avg_requests

    rng = np.random.RandomState(seed)

    arrivals = []
    user_time = 0.0

    for user_id, indices in user_groups.items():
        for i, index in enumerate(indices):
            arrivals.append(
                {
                    "request_index": index,
                    "user_id": user_id,
                    "arrival_time": user_time + i * intra_delay,
                }
            )

        # Poisson user arrivals: exponential intervals.
        user_time += rng.gamma(
            shape=1.0,
            scale=1.0 / user_rate,
        )

    # Sort requests by their intended arrival time.
    arrivals.sort(key=lambda r: r["arrival_time"])

    return arrivals


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--workload",
        choices=["wl1", "wl2"],
        required=True,
    )
    parser.add_argument("--qps", type=float, required=True)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    data_dir = Path(__file__).resolve().parent / "generated"

    with open(data_dir / f"{args.workload}.json") as f:
        dataset = json.load(f)

    arrivals = generate_arrivals(
        dataset,
        qps=args.qps,
        seed=args.seed,
    )

    output = data_dir / (
        f"{args.workload}_arrivals_qps{args.qps:g}_seed{args.seed}.json"
    )

    with open(output, "w") as f:
        json.dump(arrivals, f, indent=2)

    print(f"Workload: {args.workload}")
    print(f"Target QPS: {args.qps}")
    print(f"Seed: {args.seed}")
    print(f"Total requests: {len(arrivals)}")
    print(f"First arrival: {arrivals[0]['arrival_time']:.3f}s")
    print(f"Last arrival: {arrivals[-1]['arrival_time']:.3f}s")
    print(f"Saved to: {output}")


if __name__ == "__main__":
    main()
