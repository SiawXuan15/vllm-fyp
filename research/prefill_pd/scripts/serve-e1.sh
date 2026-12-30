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
#   E1_EXEC_MODE: eager (default; both workers --enforce-eager, as in every
#     run before the mixed mode existed) or mixed (eager prefill, decode with
#     vLLM's default torch.compile and CUDA graphs, as in compiled B0) or
#     compiled (both workers with vLLM's default torch.compile and CUDA graphs).
#   E1_PREFILL_IMPL: eager (default; the Python chunk loop, eager or mixed
#     mode only) or op (compiled mode only: the prefill worker runs every
#     LlamaMLP as an opaque custom op with balanced chunks of at most
#     E1_PREFILL_CHUNK_SIZE rows; 0 inserts the op without chunking). In
#     compiled mode with impl eager the prefill chunk size must be 0 (E1-off).
#     Decode and proxy always run with chunk 0 and no op, whatever they inherit.
#   E1_PROXY: toy (default; upstream toy proxy) or research (E1_RESEARCH_PROXY,
#     the corrected B0 research proxy, verified by the caller).
#   E1_SERVED_MODEL_NAME (default e1-pdd).
#   E1_CUDAGRAPH_METRICS=1 adds --cudagraph-metrics (vLLM logs the CUDA-graph
#     runtime mode of every scheduled batch). Untimed runs only.
#   E1_LAUNCH_RECORD=1 prints one "E1_LAUNCH {json}" line with the resolved
#     settings before starting (performance runner evidence; off by default).
set -euo pipefail

: "${E1_REPO:?}" "${E1_PY:?}" "${E1_PIN:?}" "${MODEL:?}" "${DTYPE:?}"
: "${MAX_MODEL_LEN:?}" "${MAX_BATCHED_TOKENS:?}" "${MAX_NUM_SEQS:?}"
: "${GPU_MEMORY_UTILIZATION:?}" "${E1_PREFILL_CHUNK_SIZE:?}"
[[ $(uname -s) == Linux ]] || { echo 'Linux NVIDIA server required' >&2; exit 1; }
[[ $E1_PREFILL_CHUNK_SIZE =~ ^(0|[1-9][0-9]*)$ ]] || {
    echo "Invalid E1_PREFILL_CHUNK_SIZE: $E1_PREFILL_CHUNK_SIZE" >&2; exit 1; }
EXEC_MODE=${E1_EXEC_MODE:-eager}
[[ $EXEC_MODE == eager || $EXEC_MODE == mixed || $EXEC_MODE == compiled ]] || {
    echo "Invalid E1_EXEC_MODE: $EXEC_MODE (eager|mixed|compiled)" >&2; exit 1; }
IMPL=${E1_PREFILL_IMPL:-eager}
[[ $IMPL == eager || $IMPL == op ]] || {
    echo "Invalid E1_PREFILL_IMPL: $IMPL (eager|op)" >&2; exit 1; }
if [[ $IMPL == op && $EXEC_MODE != compiled ]]; then
    echo 'E1_PREFILL_IMPL=op requires E1_EXEC_MODE=compiled' >&2; exit 1
fi
# Only the prefill worker can run hybrid prefilling; decode and proxy ignore
# the chunk size and implementation they inherit (forced off below).
if [[ ${1:-} == prefill && $EXEC_MODE == compiled && $IMPL == eager \
      && $E1_PREFILL_CHUNK_SIZE != 0 ]]; then
    echo 'Compiled mode chunks only with E1_PREFILL_IMPL=op' >&2; exit 1
fi
[[ ${1:-} == prefill ]] || IMPL=none
PROXY=${E1_PROXY:-toy}
[[ $PROXY == toy || $PROXY == research ]] || {
    echo "Invalid E1_PROXY: $PROXY (toy|research)" >&2; exit 1; }
SERVED_NAME=${E1_SERVED_MODEL_NAME:-e1-pdd}
CG_METRICS=${E1_CUDAGRAPH_METRICS:-0}
[[ $CG_METRICS == 0 || $CG_METRICS == 1 ]] || {
    echo "Invalid E1_CUDAGRAPH_METRICS: $CG_METRICS (0|1)" >&2; exit 1; }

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

launch_record() {  # launch_record ROLE ENFORCE_EAGER CHUNK UTIL
    [[ ${E1_LAUNCH_RECORD:-0} == 1 ]] || return 0
    printf 'E1_LAUNCH {"role":"%s","exec_mode":"%s","enforce_eager":%s,' \
        "$1" "$EXEC_MODE" "$2"
    printf '"chunk":%s,"proxy":"%s","served_model_name":"%s",' "$3" "$PROXY" "$SERVED_NAME"
    printf '"probe":%s,"probe_steps":"%s","probe_modules":"%s",' \
        "$([[ -n ${E1_PROBE_DIR:-} ]] && echo true || echo false)" \
        "${E1_PROBE_STEPS:-0}" "${E1_PROBE_MODULES:-1}"
    printf '"gpu_memory_utilization":"%s","max_num_seqs":"%s","cache_root":"%s",' \
        "$4" "$MAX_NUM_SEQS" "${VLLM_CACHE_ROOT:-}"
    if [[ $EXEC_MODE == compiled ]]; then printf '"prefill_impl":"%s",' "$IMPL"; fi
    printf '"cudagraph_metrics":"%s","logging_level":"%s"}\n' \
        "$CG_METRICS" "${VLLM_LOGGING_LEVEL:-}"
}

role=${1:-}
case "$role" in
  prefill) port=$PREFILL_PORT; side=5610; kv_role=kv_producer
    chunk=$E1_PREFILL_CHUNK_SIZE
    util=${E1_GPU_MEMORY_UTILIZATION:-$GPU_MEMORY_UTILIZATION} ;;
  decode) port=$DECODE_PORT; side=5611; kv_role=kv_consumer; chunk=0
    util=$GPU_MEMORY_UTILIZATION ;;
  proxy)
    unset VLLM_HYBRID_PREFILL_IMPL VLLM_HYBRID_PREFILL_CHUNK_SIZE
    launch_record proxy null 0 ""
    if [[ $PROXY == research ]]; then
        : "${E1_RESEARCH_PROXY:?Set E1_RESEARCH_PROXY to the verified research proxy}"
        exec "$E1_PY" "$E1_RESEARCH_PROXY" \
          --host "$HOST" --port "$PROXY_PORT" \
          --prefiller-hosts "$HOST" --prefiller-ports "$PREFILL_PORT" \
          --decoder-hosts "$HOST" --decoder-ports "$DECODE_PORT"
    fi
    exec "$E1_PY" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
      --host "$HOST" --port "$PROXY_PORT" \
      --prefiller-hosts "$HOST" --prefiller-ports "$PREFILL_PORT" \
      --decoder-hosts "$HOST" --decoder-ports "$DECODE_PORT" ;;
  *) echo 'Usage: serve-e1.sh prefill|decode|proxy' >&2; exit 2 ;;
esac

: "${E1_GPU:?Set E1_GPU to one PBS-assigned CUDA device}"
export CUDA_VISIBLE_DEVICES=$E1_GPU VLLM_NIXL_SIDE_CHANNEL_PORT=$side
export VLLM_HYBRID_PREFILL_CHUNK_SIZE=$chunk
unset VLLM_HYBRID_PREFILL_IMPL
if [[ $EXEC_MODE == compiled && $role == prefill && $IMPL == op ]]; then
    export VLLM_HYBRID_PREFILL_IMPL=op
fi
eager=(--enforce-eager)
if [[ $EXEC_MODE == mixed && $role == decode ]]; then eager=(); fi
if [[ $EXEC_MODE == compiled ]]; then eager=(); fi
observe=()
if [[ $CG_METRICS == 1 ]]; then observe=(--cudagraph-metrics); fi
probe=()
if [[ -n ${E1_PROBE_DIR:-} ]]; then
    export E1_PROBE_DIR E1_PROBE_LABEL=$role
    # A compiled worker must not register module hooks; it records scheduler
    # steps instead (see e1_worker_probe.py).
    if [[ $EXEC_MODE == mixed ]]; then
        export E1_PROBE_STEPS=1
        if [[ $role == decode ]]; then export E1_PROBE_MODULES=0; fi
    fi
    # Both workers compiled: step records only, plus the custom op's own
    # records on an op prefill worker (the op body runs outside the graph).
    if [[ $EXEC_MODE == compiled ]]; then
        export E1_PROBE_STEPS=1 E1_PROBE_MODULES=0
        if [[ $role == prefill && $IMPL == op ]]; then export E1_PROBE_OP=1; fi
    fi
    probe=(--worker-extension-cls e1_worker_probe.E1Probe)
fi
launch_record "$role" "$([[ ${#eager[@]} -gt 0 ]] && echo true || echo false)" "$chunk" "$util"
exec "$E1_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --served-model-name "$SERVED_NAME" --tokenizer "$MODEL" --host "$HOST" --port "$port" \
  --dtype "$DTYPE" --max-model-len "$MAX_MODEL_LEN" \
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS" --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$util" ${eager[@]+"${eager[@]}"} \
  --enable-prefix-caching --enable-chunked-prefill --scheduling-policy fcfs \
  --seed 0 ${probe[@]+"${probe[@]}"} ${observe[@]+"${observe[@]}"} \
  --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$kv_role\",\"kv_load_failure_policy\":\"fail\"}"
