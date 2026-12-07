# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Adapted from the PrefillOnly experimental artifact.
# Paper: https://arxiv.org/abs/2505.07203
# Artifact: https://zenodo.org/records/16972909
# Original file: eval/end_to_end/generate_dataset_linkedin.py
#
# Modified for vLLM Prefill-Decode Disaggregation experiments:
# - Replaced FlexibleArgumentParser with ArgumentParser.
# - Removed unused imports.
# - Refactored length clamping and code formatting.
# - Preserved original dataset generation behavior.

import json
import random
from argparse import ArgumentParser


def clamp(value, lo, hi):
    return max(lo, min(value, hi))


def generate_dataset(args):
    random.seed(args.shuffle_seed)

    records = []
    for user_idx in range(args.num_users):
        user_name = f"user{user_idx}"

        user_history_length = int(
            random.gauss(args.user_history_mean, args.user_history_std)
        )
        user_history_length = clamp(
            user_history_length, args.user_history_min, args.user_history_max
        )
        user_history = " ".join(["Hi"] * user_history_length)

        for doc_idx in range(args.num_documents):
            doc_name = f"document{doc_idx}"
            document_length = int(random.gauss(args.document_mean, args.document_std))
            document_length = clamp(
                document_length, args.document_min, args.document_max
            )
            doc_text = " ".join(["Hi"] * document_length)

            user_text = f"{user_name}:\n{user_history}\n\n{doc_name}:\n{doc_text}"
            records.append(
                {
                    "id": f"{user_idx}",  # or f"{user_idx}_{doc_idx}" for unique IDs
                    "conversations": [
                        {"from": "human", "value": user_text},
                        {"from": "gpt", "value": ""},
                    ],
                }
            )

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"Dataset saved to {args.output_json}")


if __name__ == "__main__":
    parser = ArgumentParser(description="Generate Long Document QA dataset.")
    parser.add_argument("--user-history-mean", type=float, default=20000)
    parser.add_argument("--user-history-std", type=float, default=3000)
    parser.add_argument("--user-history-min", type=int, default=10)
    parser.add_argument("--user-history-max", type=int, default=40000)
    parser.add_argument("--num-users", type=int, default=8)
    parser.add_argument("--num-documents", type=int, default=50)
    parser.add_argument("--document-mean", type=float, default=1500)
    parser.add_argument("--document-std", type=float, default=500)
    parser.add_argument("--document-min", type=int, default=100)
    parser.add_argument("--document-max", type=int, default=3000)
    parser.add_argument("--shuffle-seed", type=int, default=0)
    parser.add_argument("--output-json", type=str, default="test_data_modify.json")
    args = parser.parse_args()
    generate_dataset(args)
