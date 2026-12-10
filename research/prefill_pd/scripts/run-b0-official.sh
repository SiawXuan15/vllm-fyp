#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Official B0 benchmark: one repetition of the 12 frozen conditions
# (configs/official-conditions.json) in the frozen per-repetition order.
# Every run is a fresh prefill/decode/proxy start in its own child process.
#
# Usage: REPETITION=repN EXPECTED_COMMIT=<40-hex> run-b0-official.sh CAMPAIGN_ROOT
#
# CAMPAIGN_ROOT is shared by all jobs of the campaign. Each attempt gets a new
# directory runs/<run_id>/attempt-NN-<job>; nothing is ever overwritten. Runs
# that already have an execution-valid attempt are skipped, so resubmitting a
# repetition only fills in missing or execution-invalid runs.

set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$SCRIPTS")"
REPO="$(git -C "$ROOT" rev-parse --show-toplevel)"
WORKLOADS="$ROOT/workloads"
SERVE="$SCRIPTS/serve-b0.sh"
SELF="$SCRIPTS/run-b0-official.sh"
ANALYZE="$ROOT/analysis/analyze_official.py"
MANIFEST="${OFFICIAL_MANIFEST:-$ROOT/configs/official-conditions.json}"

: "${REPETITION:?Set REPETITION=rep1|rep2|rep3}"
: "${EXPECTED_COMMIT:?Set EXPECTED_COMMIT to the full campaign commit hash}"
: "${MODEL:?Source b0.env first}"
: "${BASELINE_COMMIT:?}"
: "${WORKLOAD_PYTHON:?Source official.env first}"
: "${OUTPUT_LEN:?}"
: "${PREFILL_MAX_NUM_SEQS:?}"
: "${DECODE_MAX_NUM_SEQS:?}"
: "${MAX_BATCHED_TOKENS:?}"
: "${MAX_MODEL_LEN:?}"
: "${GPU_MEMORY_UTILIZATION:?}"
: "${DTYPE:?}"
: "${PREFILL_GPU:?}"
: "${DECODE_GPU:?}"
: "${SERVER_STARTUP_TIMEOUT:?}"
: "${BENCHMARK_TIMEOUT:?}"
: "${GPU_SAMPLE_INTERVAL_MS:?}"
: "${PREFILL_PORT:?}"
: "${DECODE_PORT:?}"
: "${PROXY_PORT:?}"
export SERVER_POLL_INTERVAL="${SERVER_POLL_INTERVAL:-5}"
export GPU_IDLE_TIMEOUT="${GPU_IDLE_TIMEOUT:-120}"
export WARMUP_OUTPUT_LEN=128
export ARRIVAL_MODE=timed-frozen-trace

# shellcheck source=b0-common.sh
source "$SCRIPTS/b0-common.sh"

# ---------------------------------------------------------------------------
# Attempt (child process): one run on fresh servers.
# ---------------------------------------------------------------------------

# Log sizes just before servers are stopped. Anything later in a log comes
# from the orderly shutdown and is never classified as a runtime error.
mark_shutdown() {
    local out="$1" name sep=""
    [[ -e $out/log-offsets-at-shutdown.json ]] && return 0
    {
        printf '{'
        for name in prefill.log decode.log proxy.log; do
            [[ -e $out/$name ]] || continue
            printf '%s"%s": %s' "$sep" "$name" "$(wc -c < "$out/$name" | tr -d ' ')"
            sep=", "
        done
        printf '}\n'
    } > "$out/log-offsets-at-shutdown.json"
}

run_attempt() {
    local out="$1" cid="$2" workload="$3" trace="$4"
    local prefill_pid decode_pid proxy_pid

    ATTEMPT_OUT="$out"
    exec > >(tee -a "$out/console.log") 2>&1

    # Runs after run_attempt returns, so it must not use its locals.
    # shellcheck disable=SC2329  # invoked via trap
    on_exit() {
        local rc=$?
        trap - EXIT
        mark_shutdown "$ATTEMPT_OUT"
        cleanup || rc=1
        if (( rc != 0 )) && [[ ! -e $ATTEMPT_OUT/FINISHED ]]; then
            touch "$ATTEMPT_OUT/INCOMPLETE"
        fi
        exit "$rc"
    }
    trap on_exit EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    echo
    echo "======================================"
    echo "Run: $B0_RUN_ID ($(basename "$out"))"
    echo "Condition: $cid  Workload: $workload  Trace: $trace"
    echo "Started: $(date --iso-8601=seconds)"
    echo "======================================"
    date --iso-8601=seconds > "$out/started-at.txt"

    check_ports
    wait_gpus_idle "$out/gpu-state-before-start.csv"

    setsid bash "$SERVE" prefill > "$out/prefill.log" 2>&1 &
    prefill_pid=$!
    PIDS+=("$prefill_pid")
    setsid bash "$SERVE" decode > "$out/decode.log" 2>&1 &
    decode_pid=$!
    PIDS+=("$decode_pid")

    wait_http "$PREFILL_PORT" /health "$prefill_pid"
    wait_http "$DECODE_PORT" /health "$decode_pid"

    setsid bash "$SERVE" proxy > "$out/proxy.log" 2>&1 &
    proxy_pid=$!
    PIDS+=("$proxy_pid")
    wait_http "$PROXY_PORT" /healthcheck "$proxy_pid"

    warmup "$out"

    cp "$ROOT/$trace" "$out/arrivals.json"
    "$WORKLOAD_PYTHON" - "$MANIFEST" "$cid" "$out/arrivals.json" <<'PY'
import hashlib
import json
import sys

manifest, cid, path = sys.argv[1:]
expected = {c["id"]: c for c in json.load(open(manifest))["conditions"]}[cid]
digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
if digest != expected["trace_sha256"]:
    raise SystemExit(f"Trace checksum mismatch for {cid}")
print(f"Frozen trace {cid} verified ({digest[:16]})")
PY

    capture_metrics "$out" before
    gpu_snapshot "$out/gpu-state-before-benchmark.csv"

    nvidia-smi \
        --query-gpu=timestamp,uuid,memory.used,utilization.gpu \
        --format=csv \
        -lms "$GPU_SAMPLE_INTERVAL_MS" \
        > "$out/gpu-samples.csv" &
    # shellcheck disable=SC2034  # read by stop_monitor in b0-common.sh
    MONITOR_PID=$!

    local cmd=(
        timeout --kill-after=15s "$BENCHMARK_TIMEOUT"
        "$WORKLOAD_PYTHON" -u "$WORKLOADS/benchmark_pdd.py"
        --dataset "$WORKLOADS/generated/${workload}.json"
        --arrivals "$out/arrivals.json"
        --output "$out/result.json"
        --model b0
        --output-len "$OUTPUT_LEN"
        --url "http://127.0.0.1:$PROXY_PORT/v1/completions"
    )
    printf '%q ' "${cmd[@]}" > "$out/benchmark-command.sh"
    printf '\n' >> "$out/benchmark-command.sh"

    # Background + wait so a TERM from the driver is handled immediately.
    local benchmark_rc=0
    "${cmd[@]}" > >(tee "$out/benchmark.log") 2>&1 &
    BENCH_PID=$!
    wait "$BENCH_PID" || benchmark_rc=$?
    BENCH_PID=""

    stop_monitor
    printf '%s\n' "$benchmark_rc" > "$out/benchmark-exit-code.txt"
    if (( benchmark_rc != 0 )); then
        echo "Benchmark aborted (exit $benchmark_rc); retaining incomplete logs" >&2
        exit "$benchmark_rc"
    fi

    # A server that died during the run invalidates execution.
    local pid
    for pid in "$prefill_pid" "$decode_pid" "$proxy_pid"; do
        kill -0 "$pid" 2>/dev/null || {
            echo "Server process $pid exited during the benchmark" >&2
            exit 1
        }
    done

    capture_metrics "$out" after
    gpu_snapshot "$out/gpu-state-after-benchmark.csv"

    "$WORKLOAD_PYTHON" "$ROOT/analysis/analyze_results.py" \
        --results "$out/result.json" > "$out/analysis.txt"

    mark_shutdown "$out"
    cleanup
    check_ports
    wait_gpus_idle "$out/gpu-state-after-cleanup.csv"

    date --iso-8601=seconds > "$out/finished-at.txt"
    touch "$out/FINISHED"
    echo "Attempt finished: $(date --iso-8601=seconds)"
}

if [[ ${1:-} == --attempt ]]; then
    (( $# == 5 )) || { echo 'Usage: run-b0-official.sh --attempt DIR COND WL TRACE' >&2; exit 2; }
    run_attempt "$2" "$3" "$4" "$5"
    exit 0
fi

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

(( $# == 1 )) || { echo 'Usage: run-b0-official.sh CAMPAIGN_ROOT' >&2; exit 2; }

[[ $(uname -s) == Linux ]] || { echo 'Linux GPU node required' >&2; exit 1; }
[[ $EXPECTED_COMMIT =~ ^[0-9a-f]{40}$ ]] || {
    echo 'EXPECTED_COMMIT must be a full 40-character lowercase commit hash' >&2
    exit 1
}
[[ $PREFILL_PORT == 8100 && $DECODE_PORT == 8200 && $PROXY_PORT == 8192 ]] || {
    echo 'Ports must match serve-b0.sh' >&2
    exit 1
}
[[ $PREFILL_GPU == GPU-* && $DECODE_GPU == GPU-* && $PREFILL_GPU != "$DECODE_GPU" ]] || {
    echo 'PREFILL_GPU and DECODE_GPU must be distinct GPU UUIDs' >&2
    exit 1
}
# The proxy keep-alive (2 s) must stay below vLLM's server keep-alive (5 s).
[[ ${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-5} == 5 ]] || {
    echo 'VLLM_HTTP_TIMEOUT_KEEP_ALIVE must be unset or 5 (frozen server keep-alive)' >&2
    exit 1
}
for tool in uv setsid timeout nvidia-smi curl sha256sum; do
    command -v "$tool" >/dev/null || { echo "Missing tool: $tool" >&2; exit 1; }
done

cd "$REPO"

# Commit verification: the code that runs must be exactly the campaign commit.
HEAD_COMMIT="$(git rev-parse HEAD)"
[[ $HEAD_COMMIT == "$EXPECTED_COMMIT" ]] || {
    echo "HEAD $HEAD_COMMIT != EXPECTED_COMMIT $EXPECTED_COMMIT" >&2
    exit 1
}
git update-index -q --refresh
git diff --quiet HEAD -- || {
    echo 'Tracked files differ from HEAD; refusing to run' >&2
    git status --porcelain --untracked-files=no >&2
    exit 1
}

# Frozen B0 configuration, read from the manifest.
"$WORKLOAD_PYTHON" - "$MANIFEST" <<'PY'
import json
import os
import sys

m = json.load(open(sys.argv[1]))
b0 = m["b0_config"]
expected = {
    "OUTPUT_LEN": str(m["output_len"]),
    "PREFILL_MAX_NUM_SEQS": str(b0["prefill_max_num_seqs"]),
    "DECODE_MAX_NUM_SEQS": str(b0["decode_max_num_seqs"]),
    "MAX_BATCHED_TOKENS": str(b0["max_num_batched_tokens"]),
    "MAX_MODEL_LEN": str(b0["max_model_len"]),
    "GPU_MEMORY_UTILIZATION": b0["gpu_memory_utilization"],
    "DTYPE": b0["dtype"],
    "BASELINE_COMMIT": b0["baseline_commit"],
}
bad = [f"{k}={os.environ.get(k)!r} (expected {v!r})"
       for k, v in expected.items() if os.environ.get(k) != v]
if bad:
    raise SystemExit("Frozen B0 configuration mismatch: " + ", ".join(bad))
PY

MIN_OPEN_FILES=4096
raise_nofile_limit "$MIN_OPEN_FILES"

# Manifest, traces, client code and datasets; prints the plan in frozen order.
# shellcheck disable=SC2086  # RUNS is a space-separated list of condition IDs
PLAN="$("$WORKLOAD_PYTHON" "$ANALYZE" --manifest "$MANIFEST" --root "$ROOT" \
    --preflight --repetition "$REPETITION" --runs ${RUNS:-})"
[[ -n $PLAN ]] || { echo 'Empty run plan' >&2; exit 1; }
SEED="$("$WORKLOAD_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["seed"])' "$MANIFEST")"
CAMPAIGN="$("$WORKLOAD_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["campaign"])' "$MANIFEST")"

# One campaign per root, so results from different campaigns (e.g. before and
# after the proxy fix) can never be mixed. The root's name is the campaign ID.
[[ $(basename "$1") == "$CAMPAIGN" ]] || {
    echo "CAMPAIGN_ROOT must be named $CAMPAIGN (got $(basename "$1"))" >&2
    exit 1
}
if [[ -d $1 ]]; then
    [[ -e $1/campaign.json ]] || {
        echo "$1 exists without campaign.json; refusing to mix campaigns" >&2
        exit 1
    }
    "$WORKLOAD_PYTHON" - "$1/campaign.json" "$CAMPAIGN" <<'PY'
import json
import sys

found = json.load(open(sys.argv[1])).get("campaign")
if found != sys.argv[2]:
    raise SystemExit(f"Campaign root belongs to {found!r}, not {sys.argv[2]!r}")
PY
else
    mkdir "$1"
    printf '{"campaign": "%s", "created": "%s"}\n' \
        "$CAMPAIGN" "$(date --iso-8601=seconds)" > "$1/campaign.json"
fi
CAMPAIGN_ROOT="$(cd "$1" && pwd)"
JOB_ID="${PBS_JOBID:-local-$(date +%Y%m%dT%H%M%S)-$$}"
JOB_DIR="$CAMPAIGN_ROOT/jobs/$JOB_ID"
mkdir -p "$CAMPAIGN_ROOT/runs" "$CAMPAIGN_ROOT/jobs"
mkdir "$JOB_DIR"

CONFIG_NAMES=(
    MODEL BASELINE_COMMIT DTYPE
    MAX_MODEL_LEN MAX_BATCHED_TOKENS
    MAX_NUM_SEQS PREFILL_MAX_NUM_SEQS DECODE_MAX_NUM_SEQS
    GPU_MEMORY_UTILIZATION
    PREFILL_GPU DECODE_GPU
    UCX_TLS UCX_NET_DEVICES
    OUTPUT_LEN WARMUP_OUTPUT_LEN ARRIVAL_MODE
    VLLM_LOGGING_LEVEL SERVER_STARTUP_TIMEOUT SERVER_POLL_INTERVAL
    GPU_IDLE_TIMEOUT BENCHMARK_TIMEOUT VLLM_HTTP_TIMEOUT_KEEP_ALIVE
    GPU_SAMPLE_INTERVAL_MS PREFILL_PORT DECODE_PORT PROXY_PORT
    REPETITION EXPECTED_COMMIT
)

write_config() {
    local name
    for name in "${CONFIG_NAMES[@]}"; do
        printf '%s=%q\n' "$name" "${!name-}"
    done > "$1"
}

record_job_metadata() {
    git rev-parse HEAD > "$JOB_DIR/git-commit.txt"
    git status --porcelain --untracked-files=no > "$JOB_DIR/git-status.txt"
    cp "$MANIFEST" "$JOB_DIR/official-conditions.json"
    printf '%s\n' "$PLAN" > "$JOB_DIR/plan.tsv"
    write_config "$JOB_DIR/config.env"
    "$WORKLOAD_PYTHON" -m pip freeze > "$JOB_DIR/workload-environment.txt"
    uv pip freeze --python "$REPO/.venv/bin/python" > "$JOB_DIR/vllm-environment.txt"
    .venv/bin/python -c 'from importlib.metadata import version; print(version("vllm"))' \
        > "$JOB_DIR/vllm-version.txt"
    nvidia-smi -q > "$JOB_DIR/gpu-info.txt"
    nvidia-smi topo -m > "$JOB_DIR/gpu-topology.txt"
    nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,memory.total \
        --format=csv > "$JOB_DIR/gpu-inventory.csv"
    {
        echo "hostname=$(hostname)"
        echo "started=$(date --iso-8601=seconds)"
        echo "repetition=$REPETITION"
        echo "nofile_soft_at_job_start=${NOFILE_SOFT_AT_JOB_START:-not-run-under-pbs}"
        echo "nofile_hard_at_job_start=${NOFILE_HARD_AT_JOB_START:-not-run-under-pbs}"
        echo "nofile_soft_at_runner_start=$NOFILE_SOFT_INITIAL"
        echo "nofile_hard_at_runner_start=$NOFILE_HARD_INITIAL"
        echo "nofile_soft_effective=$(ulimit -Sn)"
        echo "nofile_hard_effective=$(ulimit -Hn)"
        env | grep -E '^(PBS_(JOBID|JOBNAME|QUEUE|NODEFILE|O_WORKDIR)|CUDA_VISIBLE_DEVICES|NVIDIA_VISIBLE_DEVICES)=' \
            | sort || true
    } > "$JOB_DIR/host.txt"
    (cd "$WORKLOADS" && sha256sum -c dataset_checksums.sha256) \
        > "$JOB_DIR/dataset-checksums.txt"
    "$WORKLOAD_PYTHON" - "$ROOT" "$MANIFEST" > "$JOB_DIR/code-sha256.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
files = json.load(open(sys.argv[2]))["code_sha256"]
print(json.dumps({rel: hashlib.sha256((root / rel).read_bytes()).hexdigest()
                  for rel in files}, indent=2))
PY
}

# Next attempt number = existing attempts + 1; mkdir guarantees no overwrite.
new_attempt_dir() {
    local run_dir="$1" n
    mkdir -p "$run_dir"
    n=$(find "$run_dir" -mindepth 1 -maxdepth 1 -type d -name 'attempt-*' | wc -l)
    n=$((n + 1))
    printf '%s/attempt-%02d-%s' "$run_dir" "$n" "$JOB_ID"
}

CHILD=""
forward_signal() {
    if [[ -n $CHILD ]]; then
        kill -TERM "$CHILD" 2>/dev/null || true
        wait "$CHILD" 2>/dev/null || true
    fi
    echo "Job interrupted (exit $1)" >> "$JOB_DIR/interrupted.txt"
    exit "$1"
}
trap 'forward_signal 130' INT
trap 'forward_signal 143' TERM

record_job_metadata
printf 'run_id\tattempt\tstatus\texit_code\n' > "$JOB_DIR/runs.tsv"

invalid=0
while IFS=$'\t' read -r -u 3 cid workload trace _requests; do
    run_id="${cid}-seed${SEED}-${REPETITION}"
    run_dir="$CAMPAIGN_ROOT/runs/$run_id"

    existing="$("$WORKLOAD_PYTHON" "$ANALYZE" --manifest "$MANIFEST" --root "$ROOT" \
        --expected-commit "$EXPECTED_COMMIT" --first-valid "$run_dir")"
    if [[ -n $existing ]]; then
        echo "Skipping $run_id: execution-valid attempt $(basename "$existing") exists"
        printf '%s\t%s\tskipped-existing-valid\t-\n' "$run_id" "$(basename "$existing")" \
            >> "$JOB_DIR/runs.tsv"
        continue
    fi

    out="$(new_attempt_dir "$run_dir")"
    mkdir "$out"
    write_config "$out/config.env"
    for f in git-commit.txt git-status.txt dataset-checksums.txt code-sha256.json; do
        cp "$JOB_DIR/$f" "$out/$f"
    done
    "$WORKLOAD_PYTHON" - "$out/attempt.json" <<PY
import json
import sys

json.dump({
    "run_id": "$run_id",
    "condition": "$cid",
    "workload": "$workload",
    "repetition": "$REPETITION",
    "seed": $SEED,
    "attempt": "$(basename "$out")",
    "job_id": "$JOB_ID",
    "trace": "$trace",
}, open(sys.argv[1], "x"), indent=2)
PY

    rc=0
    B0_RUN_ID="$run_id" bash "$SELF" --attempt "$out" "$cid" "$workload" "$trace" &
    CHILD=$!
    wait "$CHILD" || rc=$?
    CHILD=""

    vrc=0
    "$WORKLOAD_PYTHON" "$ANALYZE" --manifest "$MANIFEST" --root "$ROOT" \
        --expected-commit "$EXPECTED_COMMIT" --validate-attempt "$out" --write \
        | tee "$out/validation.txt" || vrc=$?
    if (( rc != 0 || vrc != 0 )); then
        invalid=1
        status=execution-invalid
    else
        status=execution-valid
    fi
    printf '%s\t%s\t%s\t%s\n' "$run_id" "$(basename "$out")" "$status" "$rc" \
        >> "$JOB_DIR/runs.tsv"
done 3<<< "$PLAN"

"$WORKLOAD_PYTHON" "$ANALYZE" --manifest "$MANIFEST" --root "$ROOT" \
    --expected-commit "$EXPECTED_COMMIT" --campaign-root "$CAMPAIGN_ROOT" \
    --output "$JOB_DIR/campaign-status.json" --allow-incomplete \
    | tee "$JOB_DIR/campaign-status.txt"

date --iso-8601=seconds > "$JOB_DIR/finished-at.txt"
if (( invalid )); then
    echo "Job $JOB_ID finished with execution-invalid attempts; resubmit $REPETITION to retry them" >&2
    exit 1
fi
touch "$JOB_DIR/FINISHED"
echo "Job $JOB_ID: all planned runs of $REPETITION have an execution-valid attempt"
