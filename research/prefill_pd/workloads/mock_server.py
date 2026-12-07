# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import json

from aiohttp import web

PREFILL_DELAY = 0.5
DECODE_DELAY = 0.02
SIMULATE_FAILURE = False


async def completions(request):
    payload = await request.json()

    output_len = payload.get("max_tokens", 128)

    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
        },
    )

    await response.prepare(request)

    # Simulate prefill.
    await asyncio.sleep(PREFILL_DELAY)

    # Simulate streaming generated tokens.
    for i in range(output_len):
        # Simulate incomplete response for negative testing.
        if SIMULATE_FAILURE and i == 50:
            await response.write_eof()
            return response

        if i > 0:
            await asyncio.sleep(DECODE_DELAY)

        chunk = {
            "choices": [
                {
                    "index": 0,
                    "text": " Hi",
                    "finish_reason": None,
                }
            ]
        }

        message = f"data: {json.dumps(chunk)}\n\n"

        await response.write(message.encode())

    # Simulated token usage information.
    usage = {
        "choices": [],
        "usage": {
            "prompt_tokens": len(payload["prompt"].split()),
            "completion_tokens": output_len,
        },
    }

    await response.write(f"data: {json.dumps(usage)}\n\n".encode())

    await response.write(b"data: [DONE]\n\n")
    await response.write_eof()

    return response


app = web.Application(client_max_size=10 * 1024**2)

app.router.add_post(
    "/v1/completions",
    completions,
)

web.run_app(
    app,
    host="127.0.0.1",
    port=8192,
)
