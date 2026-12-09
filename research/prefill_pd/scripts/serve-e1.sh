#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# E1 PDD launcher for matched eager E1-off / E1-on comparisons. It runs the
# separate E1 clone with process-local PYTHONPATH and leaves serve-b0.sh, its
# source guard and the B0 editable installation untouched.
#
# Usage: serve-e1.sh prefill|decode|proxy
# Required: MODEL DTYPE MAX_MODEL_LEN MAX_BATCHED_TOKENS MAX_NUM_SEQS
#   GPU_MEMORY_UTILIZATION (from b0.env), E1_REPO, E1_PY, E1_PIN,
#   E1_PREFILL_CHUNK_SIZE (0 = E1 off), E1_GPU for prefill/decode.
# Optional: E1_PROBE_DIR (correctness runs only), E1_GPU_MEMORY_UTILIZATION.
set -euo pipefail

: "${E1_REPO:?}" "${E1_PY:?}" "${E1_PIN:?}" "${MODEL:?}" "${DTYPE:?}"
: "${MAX_MODEL_LEN:?}" "${MAX_BATCHED_TOKENS:?}" "${MAX_NUM_SEQS:?}"
: "${GPU_MEMORY_UTILIZATION:?}" "${E1_PREFILL_CHUNK_SIZE:?}"
[[ $(uname -s) == Linux ]] || { echo 'Linux NVIDIA server required' >&2; exit 1; }
[[ $E1_PREFILL_CHUNK_SIZE =~ ^(0|[1-9][0-9]*)$ ]] || {
    echo "Invalid E1_PREFILL_CHUNK_SIZE: $E1_PREFILL_CHUNK_SIZE" >&2; exit 1; }

PREFILL_PORT=${E1_PREFILL_PORT:-8310}
DECODE_PORT=${E1_DECODE_PORT:-8320}
PROXY_PORT=${E1_PROXY_PORT:-8330}
HOST=127.0.0.1

export GIT_OPTIONAL_LOCKS=0
cd "$E1_REPO"
allowed=$'vllm/config/vllm.py\nvllm/envs.py\nvllm/model_executor/models/llama.py'
[[ $(git diff --name-only "$E1_PIN" -- vllm) == "$allowed" ]] || {
    echo 'E1 vllm/ diff from the pin is not exactly the three E1 files' >&2; exit 1; }
git diff --quiet "$E1_PIN" -- csrc cmake CMakeLists.txt setup.py pyproject.toml requirements
[[ -z $(git status --porcelain --untracked-files=no -- vllm) ]] || {
    echo 'Uncommitted changes under vllm/' >&2; exit 1; }
[[ -s e1-artifacts.paths ]] || { echo 'Copied artifacts missing' >&2; exit 1; }

export PYTHONPATH="$E1_REPO:$E1_REPO/research/prefill_pd/scripts"
export PYTHONDONTWRITEBYTECODE=1 VLLM_BATCH_INVARIANT=0

role=${1:-}
case "$role" in
  prefill) port=$PREFILL_PORT; side=5610; kv_role=kv_producer
    chunk=$E1_PREFILL_CHUNK_SIZE
    util=${E1_GPU_MEMORY_UTILIZATION:-$GPU_MEMORY_UTILIZATION} ;;
  decode) port=$DECODE_PORT; side=5611; kv_role=kv_consumer; chunk=0
    util=$GPU_MEMORY_UTILIZATION ;;
  proxy)
    exec "$E1_PY" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
      --host "$HOST" --port "$PROXY_PORT" \
      --prefiller-hosts "$HOST" --prefiller-ports "$PREFILL_PORT" \
      --decoder-hosts "$HOST" --decoder-ports "$DECODE_PORT" ;;
  *) echo 'Usage: serve-e1.sh prefill|decode|proxy' >&2; exit 2 ;;
esac

: "${E1_GPU:?Set E1_GPU to one PBS-assigned CUDA device}"
export CUDA_VISIBLE_DEVICES=$E1_GPU VLLM_NIXL_SIDE_CHANNEL_PORT=$side
export VLLM_HYBRID_PREFILL_CHUNK_SIZE=$chunk
probe=()
if [[ -n ${E1_PROBE_DIR:-} ]]; then
    export E1_PROBE_DIR E1_PROBE_LABEL=$role
    probe=(--worker-extension-cls e1_worker_probe.E1Probe)
fi
exec "$E1_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name e1-pdd --tokenizer "$MODEL" --host "$HOST" --port "$port" \
  --dtype "$DTYPE" --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$util" --enforce-eager \
  --enable-prefix-caching --enable-chunked-prefill --scheduling-policy fcfs \
  --seed 0 ${probe[@]+"${probe[@]}"} \
  --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$kv_role\",\"kv_load_failure_policy\":\"fail\"}"
