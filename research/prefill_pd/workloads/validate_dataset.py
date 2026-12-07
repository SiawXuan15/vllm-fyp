# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer

MODEL = os.environ.get("MODEL_PATH", "meta-llama/Llama-3.1-8B")
MAX_MODEL_LEN = 65536
OUTPUT_LEN = 128

DATA_DIR = Path(__file__).resolve().parent / "generated"

tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    local_files_only=True,
)

for name in ["wl1", "wl2"]:
    with open(DATA_DIR / f"{name}.json") as f:
        data = json.load(f)

    users = Counter(r["id"] for r in data)

    lengths = []

    for request in data:
        text = request["conversations"][0]["value"]

        tokens = tokenizer.encode(text, add_special_tokens=True)

        lengths.append(len(tokens))

    exceeded = sum(length + OUTPUT_LEN > MAX_MODEL_LEN for length in lengths)

    print(f"\n--- {name.upper()} ---")
    print(f"Total users: {len(users)}")
    print(f"Total requests: {len(data)}")
    print(f"Requests per user: {set(users.values())}")
    print(f"Min input tokens: {min(lengths):,}")
    print(f"Max input tokens: {max(lengths):,}")
    print(f"Mean input tokens: {mean(lengths):,.2f}")
    print(f"Total input tokens: {sum(lengths):,}")
    print(f"Output tokens per request: {OUTPUT_LEN}")
    print(f"Maximum context length: {MAX_MODEL_LEN:,}")
    print(f"Requests exceeding context limit: {exceeded}")
