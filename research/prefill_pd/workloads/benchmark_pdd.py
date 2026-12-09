# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp


async def send_request(session, request, arrival, start_time, args):
    prompt = request["conversations"][0]["value"]

    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": args.output_len,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    request_start = time.perf_counter()
    trace_ctx = {}
    first_token_time = None
    last_token_time = None
    output_tokens = None
    input_tokens = None
    stream_completed = False

    result = {
        "request_index": arrival["request_index"],
        "user_id": arrival["user_id"],
        "expected_arrival": arrival["arrival_time"],
        "actual_arrival": request_start - start_time,
        "success": False,
    }

    try:
        async with session.post(
            args.url, json=payload, trace_request_ctx=trace_ctx
        ) as response:
            response.raise_for_status()

            async for line in response.content:
                line = line.decode("utf-8").strip()

                if not line.startswith("data:"):
                    continue

                data = line[5:].strip()

                if data == "[DONE]":
                    stream_completed = True
                    break

                chunk = json.loads(data)

                if chunk.get("error"):
                    raise RuntimeError(str(chunk["error"]))

                now = time.perf_counter()

                for choice in chunk.get("choices", []):
                    if choice.get("text"):
                        if first_token_time is None:
                            first_token_time = now

                        last_token_time = now

                usage = chunk.get("usage")

                if usage:
                    input_tokens = usage.get("prompt_tokens")
                    output_tokens = usage.get("completion_tokens")

        end_time = time.perf_counter()

        if not stream_completed:
            raise RuntimeError("Incomplete streaming response")

        if first_token_time is None:
            raise RuntimeError("No generated text received")

        if input_tokens is None or output_tokens is None:
            raise RuntimeError("Missing token usage information")

        if output_tokens != args.output_len:
            raise RuntimeError(
                f"Expected {args.output_len} output tokens, "
                f"but received {output_tokens}"
            )
        ttft = first_token_time - request_start
        jct = end_time - request_start

        tpot = None

        if output_tokens is not None and output_tokens > 1:
            tpot = (last_token_time - first_token_time) / (output_tokens - 1)

        result.update(
            {
                "success": True,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "ttft": ttft,
                "tpot": tpot,
                "jct": jct,
            }
        )

        print(
            f"[DONE] Request {arrival['request_index']} | "
            f"TTFT: {ttft:.3f}s | "
            f"JCT: {jct:.3f}s"
        )

    except Exception as e:
        result["error"] = str(e)

        print(f"[FAILED] Request {arrival['request_index']}: {e}")

    # Last request-body chunk handed to the transport (after connect).
    if "request_sent" in trace_ctx:
        result["request_sent"] = trace_ctx["request_sent"] - start_time

    return result


async def on_request_chunk_sent(session, context, params):
    # aiohttp calls this immediately before writing each body chunk; buffered
    # headers are coalesced into the first write. Keep the last chunk.
    context.trace_request_ctx["request_sent"] = time.perf_counter()


async def run_benchmark(dataset, arrivals, args):
    timeout = aiohttp.ClientTimeout(total=3600)
    # No client-side connection cap.
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0)
    trace = aiohttp.TraceConfig()
    trace.on_request_chunk_sent.append(on_request_chunk_sent)

    async with aiohttp.ClientSession(
        timeout=timeout,
        connector=connector,
        trace_configs=[trace],
    ) as session:
        start_unix = time.time()
        start_time = time.perf_counter()
        tasks = []

        for arrival in arrivals:
            elapsed = time.perf_counter() - start_time

            delay = max(0, arrival["arrival_time"] - elapsed)

            await asyncio.sleep(delay)

            request = dataset[arrival["request_index"]]

            task = asyncio.create_task(
                send_request(
                    session,
                    request,
                    arrival,
                    start_time,
                    args,
                )
            )

            tasks.append(task)

        results = await asyncio.gather(*tasks)
        duration = time.perf_counter() - start_time

    return results, duration, start_unix


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", required=True)
    parser.add_argument("--arrivals", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="b0")
    parser.add_argument("--output-len", type=int, default=128)
    parser.add_argument("--limit", type=int, default=None)

    parser.add_argument(
        "--url",
        default="http://localhost:8192/v1/completions",
    )

    args = parser.parse_args()

    with open(args.dataset) as f:
        dataset = json.load(f)

    with open(args.arrivals) as f:
        arrivals = json.load(f)

    if args.limit is not None:
        arrivals = arrivals[: args.limit]

    results, duration, start_unix = asyncio.run(run_benchmark(dataset, arrivals, args))

    successful = sum(r["success"] for r in results)

    summary = {
        "configuration": vars(args),
        "total_requests": len(results),
        "successful_requests": successful,
        "failed_requests": len(results) - successful,
        "duration": duration,
        "start_unix": start_unix,
        "end_unix": start_unix + duration,
        "results": results,
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n--- Benchmark Summary ---")
    print(f"Total requests: {len(results)}")
    print(f"Successful: {successful}")
    print(f"Failed: {len(results) - successful}")
    print(f"Duration: {duration:.3f}s")
    print(f"Results saved to: {output}")


if __name__ == "__main__":
    main()
