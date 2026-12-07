# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import asyncio
import json
import time
from pathlib import Path


async def send_request(request, start_time):
    request_id = request["request_index"]
    user_id = request["user_id"]

    actual_arrival = time.perf_counter() - start_time

    print(
        f"[SENT] Request {request_id} | "
        f"User {user_id} | "
        f"Expected: {request['arrival_time']:.3f}s | "
        f"Actual: {actual_arrival:.3f}s"
    )

    # Simulate a request taking 3 seconds.
    await asyncio.sleep(3)

    completion_time = time.perf_counter() - start_time

    print(f"[DONE] Request {request_id} | Completed: {completion_time:.3f}s")


async def replay_arrivals(arrivals):
    start_time = time.perf_counter()
    tasks = []

    for request in arrivals:
        elapsed = time.perf_counter() - start_time

        delay = max(0, request["arrival_time"] - elapsed)

        await asyncio.sleep(delay)

        task = asyncio.create_task(send_request(request, start_time))

        tasks.append(task)

    await asyncio.gather(*tasks)

    duration = time.perf_counter() - start_time

    print(f"\nTotal requests: {len(tasks)}")
    print(f"Total duration: {duration:.3f}s")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--arrivals", required=True)

    parser.add_argument("--limit", type=int, default=None)

    args = parser.parse_args()

    with open(Path(args.arrivals)) as f:
        arrivals = json.load(f)

    if args.limit is not None:
        arrivals = arrivals[: args.limit]

    asyncio.run(replay_arrivals(arrivals))


if __name__ == "__main__":
    main()
