#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p generated

python3 generate_dataset_linkedin.py \
    --num-users 60 \
    --num-documents 1 \
    --user-history-mean 40000 \
    --user-history-std 10000 \
    --user-history-min 10000 \
    --user-history-max 60000 \
    --document-mean 2 \
    --document-std 1 \
    --document-min 1 \
    --document-max 3 \
    --shuffle-seed 0 \
    --output-json generated/wl2.json