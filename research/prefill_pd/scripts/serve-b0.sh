#!/usr/bin/env bash
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
: "${MODEL:?Source completed b0 config first}"
: "${BASELINE_COMMIT:?}"
[[ $(uname -s) == Linux ]] || { echo 'Linux NVIDIA server required' >&2; exit 1; }
code=(vllm tests examples requirements csrc rust cmake
      CMakeLists.txt setup.py pyproject.toml)
git merge-base --is-ancestor "$BASELINE_COMMIT" HEAD
git diff --quiet "$BASELINE_COMMIT" -- "${code[@]}"
[[ -z $(git ls-files --others --exclude-standard -- "${code[@]}") ]]
common=("$MODEL" --served-model-name b0 --tokenizer "$MODEL"
  --dtype "${DTYPE:?}" --max-model-len "${MAX_MODEL_LEN:?}"
  --max-num-batched-tokens "${MAX_BATCHED_TOKENS:?}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:?}"
  --enable-prefix-caching --enable-chunked-prefill --scheduling-policy fcfs
  --seed 0)
case "${1:-}" in
  prefill) gpu=${PREFILL_GPU:?}; port=8100; side=5600; role=kv_producer
    max_seqs=${PREFILL_MAX_NUM_SEQS:-${MAX_NUM_SEQS:?}} ;;
  decode) gpu=${DECODE_GPU:?}; port=8200; side=5601; role=kv_consumer
    max_seqs=${DECODE_MAX_NUM_SEQS:-${MAX_NUM_SEQS:?}} ;;
  proxy)
    # Upstream toy proxy + keepalive_expiry=2.0 (docs/official-b0.md §10).
    exec .venv/bin/python research/prefill_pd/proxy/research_proxy.py \
      --port 8192 --prefiller-hosts localhost --prefiller-ports 8100 \
      --decoder-hosts localhost --decoder-ports 8200 ;;
  *) echo 'Usage: bash serve-b0.sh prefill|decode|proxy' >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=$gpu VLLM_NIXL_SIDE_CHANNEL_PORT=$side
exec .venv/bin/vllm serve "${common[@]}" --max-num-seqs "$max_seqs" --port "$port" \
  --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\"}"
