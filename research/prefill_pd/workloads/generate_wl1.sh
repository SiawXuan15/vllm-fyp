#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p generated

python3 generate_dataset_linkedin.py \
    --num-users 20 \
    --num-documents 50 \
    --user-history-mean 14000 \
    --user-history-std 3000 \
    --user-history-min 11000 \
    --user-history-max 17000 \
    --document-mean 150 \
    --document-std 1 \
    --document-min 149 \
    --document-max 151 \
    --shuffle-seed 0 \
    --output-json generated/wl1.json