#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# B0 saturation throughput calibration: every request is submitted at t=0.
# Each (workload, repetition) runs in a child process with fresh prefill,
# decode and proxy processes; all repetitions share the seed-0 order.
#
# Usage: saturate-b0.sh NEW_RESULT_DIR

set -euo pipefail

REPO="$(git rev-parse --show-toplevel)"
ROOT="$REPO/research/prefill_pd"
WORKLOADS="$ROOT/workloads"
SERVE="$ROOT/scripts/serve-b0.sh"
SELF="$ROOT/scripts/saturate-b0.sh"

: "${MODEL:?Source b0.env first}"
: "${BASELINE_COMMIT:?}"
: "${WORKLOAD_PYTHON:?Source saturation.env first}"
: "${SATURATION_WORKLOADS:?}"
: "${SATURATION_SEED:?}"
: "${SATURATION_REPETITIONS:?}"
: "${OUTPUT_LEN:?}"
: "${PREFILL_MAX_NUM_SEQS:?}"
: "${DECODE_MAX_NUM_SEQS:?}"
: "${MAX_BATCHED_TOKENS:?}"
: "${MAX_MODEL_LEN:?}"
: "${PREFILL_GPU:?}"
: "${DECODE_GPU:?}"
: "${SERVER_STARTUP_TIMEOUT:?}"
: "${BENCHMARK_TIMEOUT:?}"
: "${GPU_SAMPLE_INTERVAL_MS:?}"
: "${PREFILL_PORT:?}"
: "${DECODE_PORT:?}"
: "${PROXY_PORT:?}"

[[ $(uname -s) == Linux ]] || { echo 'Linux GPU node required' >&2; exit 1; }
[[ $PREFILL_PORT == 8100 && $DECODE_PORT == 8200 && $PROXY_PORT == 8192 ]] || {
    echo 'Ports must match serve-b0.sh' >&2
    exit 1
}
# Frozen primary B0 configuration (docs/saturation.md).
[[ $OUTPUT_LEN == 16 && $PREFILL_MAX_NUM_SEQS == 64 && $DECODE_MAX_NUM_SEQS == 64 \
    && $MAX_BATCHED_TOKENS == 8192 && $MAX_MODEL_LEN == 65536 \
    && $SATURATION_SEED == 0 ]] || {
    echo 'Expected OUTPUT_LEN=16, PREFILL/DECODE_MAX_NUM_SEQS=64,' \
        'MAX_BATCHED_TOKENS=8192, MAX_MODEL_LEN=65536, SATURATION_SEED=0' >&2
    exit 1
}
for workload in $SATURATION_WORKLOADS; do
    [[ $workload == wl1 || $workload == wl2 ]] || {
        echo "Unknown workload: $workload" >&2
        exit 1
    }
done
seen_reps=" "
for rep in $SATURATION_REPETITIONS; do
    [[ $rep =~ ^rep[1-9][0-9]*$ ]] || { echo "Invalid repetition ID: $rep" >&2; exit 1; }
    [[ $seen_reps != *" $rep "* ]] || { echo "Duplicate repetition ID: $rep" >&2; exit 1; }
    seen_reps+="$rep "
done
# UUIDs let the idle check and GPU samples address the assigned devices.
[[ $PREFILL_GPU == GPU-* && $DECODE_GPU == GPU-* && $PREFILL_GPU != "$DECODE_GPU" ]] || {
    echo 'PREFILL_GPU and DECODE_GPU must be distinct GPU UUIDs' >&2
    exit 1
}
# All-at-once: the proxy holds ~1 inbound + 1 outbound socket per request.
MIN_OPEN_FILES=4096
NOFILE_SOFT_INITIAL=$(ulimit -Sn)
NOFILE_HARD_INITIAL=$(ulimit -Hn)
# Only ever raise: to the hard limit, or 65536 if the hard limit is unlimited.
if [[ $NOFILE_SOFT_INITIAL != unlimited ]]; then
    nofile_target=$NOFILE_HARD_INITIAL
    [[ $nofile_target != unlimited ]] || nofile_target=65536
    (( NOFILE_SOFT_INITIAL >= nofile_target )) || ulimit -Sn "$nofile_target"
fi
[[ $(ulimit -Sn) == unlimited ]] || (( $(ulimit -Sn) >= MIN_OPEN_FILES )) || {
    echo "Open-file limit soft=$(ulimit -Sn) hard=$(ulimit -Hn) < $MIN_OPEN_FILES" >&2
    exit 1
}
export WARMUP_OUTPUT_LEN=128
for tool in uv setsid timeout nvidia-smi curl sha256sum; do
    command -v "$tool" >/dev/null
done

cd "$REPO"

# ---------------------------------------------------------------------------
# Repetition (child process): one workload repetition on fresh servers.
# ---------------------------------------------------------------------------

PIDS=()
MONITOR_PID=""
BENCH_PID=""
REP_OUT=""

stop_benchmark() {
    if [[ -n "$BENCH_PID" ]]; then
        kill -TERM "$BENCH_PID" 2>/dev/null || true
        wait "$BENCH_PID" 2>/dev/null || true
        BENCH_PID=""
    fi
}

stop_monitor() {
    if [[ -n "$MONITOR_PID" ]]; then
        kill "$MONITOR_PID" 2>/dev/null || true
        wait "$MONITOR_PID" 2>/dev/null || true
        MONITOR_PID=""
    fi
}

cleanup() {
    local pid deadline alive
    stop_benchmark
    stop_monitor
    (( ${#PIDS[@]} )) || return 0
    for pid in "${PIDS[@]}"; do
        kill -TERM -- "-$pid" 2>/dev/null || true
        kill -TERM "$pid" 2>/dev/null || true
    done
    deadline=$((SECONDS + 20))
    while (( SECONDS < deadline )); do
        alive=0
        for pid in "${PIDS[@]}"; do
            if kill -0 -- "-$pid" 2>/dev/null; then alive=1; fi
        done
        if (( alive == 0 )); then break; fi
        sleep 1
    done
    for pid in "${PIDS[@]}"; do
        kill -KILL -- "-$pid" 2>/dev/null || true
        kill -KILL "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    deadline=$((SECONDS + 10))
    while :; do
        alive=0
        for pid in "${PIDS[@]}"; do
            if kill -0 -- "-$pid" 2>/dev/null; then alive=1; fi
        done
        if (( alive == 0 )); then break; fi
        if (( SECONDS >= deadline )); then
            echo 'Server process group still exists' >&2
            return 1
        fi
        sleep 1
    done
    PIDS=()
}

check_ports() {
    "$WORKLOAD_PYTHON" - "$PREFILL_PORT" "$DECODE_PORT" "$PROXY_PORT" <<'PYPORT'
import socket
import sys

for port in map(int, sys.argv[1:]):
    with socket.socket() as sock:
        sock.settimeout(2)
        if sock.connect_ex(("127.0.0.1", port)) == 0:
            raise SystemExit(f"Port {port} already has a listener")
PYPORT
}

wait_server() {
    local port="$1" pid="$2"
    local deadline=$((SECONDS + SERVER_STARTUP_TIMEOUT))
    while (( SECONDS < deadline )); do
        if curl -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            echo "Server on port $port ready"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Server on port $port exited" >&2
            return 1
        fi
        sleep 5
    done
    echo "Startup timeout on port $port" >&2
    return 1
}

capture_metrics() {
    local out="$1" stage="$2"
    curl -fsS --max-time 15 "http://127.0.0.1:$PREFILL_PORT/metrics" \
        > "$out/prefill-metrics-${stage}.txt"
    curl -fsS --max-time 15 "http://127.0.0.1:$DECODE_PORT/metrics" \
        > "$out/decode-metrics-${stage}.txt"
}

gpu_snapshot() {
    nvidia-smi \
        --query-gpu=timestamp,index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu,clocks.sm \
        --format=csv > "$1"
}

# No compute process and <1 GiB used on either assigned GPU.
wait_gpus_idle() {
    local out="$1" deadline=$((SECONDS + 120)) apps busy
    while :; do
        apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory \
            --format=csv,noheader | grep -F -e "$PREFILL_GPU" -e "$DECODE_GPU" || true)
        busy=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits \
            | grep -F -e "$PREFILL_GPU" -e "$DECODE_GPU" \
            | awk -F', *' '$2 >= 1024' || true)
        if [[ -z $apps && -z $busy ]]; then
            gpu_snapshot "$out"
            return 0
        fi
        if (( SECONDS >= deadline )); then
            echo 'Assigned GPUs not idle:' >&2
            printf '%s\n' "$apps" "$busy" >&2
            return 1
        fi
        sleep 2
    done
}

warmup() {
    local out="$1"
    # Identical to calibrate-b0.sh: 128 tokens regardless of OUTPUT_LEN.
    curl -fsS --max-time 180 \
        "http://127.0.0.1:$PROXY_PORT/v1/completions" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "b0",
            "prompt": "Explain the properties of a triangle.",
            "max_tokens": 128,
            "temperature": 0,
            "ignore_eos": true,
            "stream": false
        }' > "$out/warmup.json"

    "$WORKLOAD_PYTHON" - "$out/warmup.json" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    response = json.load(f)

assert response["choices"][0]["text"]
assert response["usage"]["completion_tokens"] == 128

print("Warm-up PASSED")
PY
}

run_repetition() {
    local result="$1" workload="$2" seed="$3" rep="$4"
    local out="$result/${workload}-saturation-seed${seed}-${rep}"
    local prefill_pid decode_pid proxy_pid

    [[ -d $result ]] || { echo "Missing result directory: $result" >&2; exit 1; }
    mkdir "$out"
    REP_OUT="$out"
    exec > >(tee -a "$out/console.log") 2>&1

    # shellcheck disable=SC2329  # invoked via trap
    on_exit() {
        local rc=$?
        trap - EXIT
        cleanup || rc=1
        if (( rc != 0 )) && [[ ! -e $REP_OUT/FINISHED ]]; then
            touch "$REP_OUT/INCOMPLETE"
        fi
        exit "$rc"
    }
    trap on_exit EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    echo
    echo "======================================"
    echo "Workload: $workload"
    echo "Arrival mode: all-at-once"
    echo "Seed: $seed"
    echo "Repetition: $rep"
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

    wait_server "$PREFILL_PORT" "$prefill_pid"
    wait_server "$DECODE_PORT" "$decode_pid"

    setsid bash "$SERVE" proxy > "$out/proxy.log" 2>&1 &
    proxy_pid=$!
    PIDS+=("$proxy_pid")

    sleep 10
    kill -0 "$proxy_pid"

    warmup "$out"

    "$WORKLOAD_PYTHON" -u "$WORKLOADS/request_arrivals.py" \
        --workload "$workload" \
        --all-at-once \
        --seed "$seed" \
        --output "$out/arrivals.json" \
        | tee "$out/arrival-generation.log"

    capture_metrics "$out" before
    gpu_snapshot "$out/gpu-state-before-benchmark.csv"

    nvidia-smi \
        --query-gpu=timestamp,uuid,memory.used,utilization.gpu \
        --format=csv \
        -lms "$GPU_SAMPLE_INTERVAL_MS" \
        > "$out/gpu-samples.csv" &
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
        touch "$out/INCOMPLETE"
        exit "$benchmark_rc"
    fi

    capture_metrics "$out" after
    gpu_snapshot "$out/gpu-state-after-benchmark.csv"

    "$WORKLOAD_PYTHON" "$ROOT/analysis/analyze_results.py" \
        --results "$out/result.json" \
        | tee "$out/analysis.txt"

    cleanup
    check_ports
    wait_gpus_idle "$out/gpu-state-after-cleanup.csv"

    date --iso-8601=seconds > "$out/finished-at.txt"
    touch "$out/FINISHED"
    echo "Repetition completed: $(date --iso-8601=seconds)"
}

if [[ ${1:-} == --repetition ]]; then
    (( $# == 5 )) || { echo 'Usage: saturate-b0.sh --repetition DIR WL SEED REP' >&2; exit 2; }
    run_repetition "$2" "$3" "$4" "$5"
    exit 0
fi

# ---------------------------------------------------------------------------
# Driver: metadata, sequential repetitions, analysis.
# ---------------------------------------------------------------------------

(( $# == 1 )) || { echo 'Usage: saturate-b0.sh NEW_RESULT_DIR' >&2; exit 2; }
mkdir "$1"
RESULT="$(cd "$1" && pwd)"

record_metadata() {
    git rev-parse HEAD > "$RESULT/git-commit.txt"
    git status --porcelain > "$RESULT/git-status.txt"
    "$WORKLOAD_PYTHON" -m pip freeze > "$RESULT/workload-environment.txt"
    uv pip freeze --python "$REPO/.venv/bin/python" > "$RESULT/vllm-environment.txt"
    .venv/bin/python -c 'from importlib.metadata import version; print(version("vllm"))' \
        > "$RESULT/vllm-version.txt"
    nvidia-smi -q > "$RESULT/gpu-info.txt"
    nvidia-smi topo -m > "$RESULT/gpu-topology.txt"
    nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,memory.total \
        --format=csv > "$RESULT/gpu-inventory.csv"
    {
        echo "hostname=$(hostname)"
        echo "started=$(date --iso-8601=seconds)"
        echo "nofile_soft_at_job_start=${NOFILE_SOFT_AT_JOB_START:-not-run-under-pbs}"
        echo "nofile_hard_at_job_start=${NOFILE_HARD_AT_JOB_START:-not-run-under-pbs}"
        echo "nofile_soft_at_runner_start=$NOFILE_SOFT_INITIAL"
        echo "nofile_hard_at_runner_start=$NOFILE_HARD_INITIAL"
        echo "nofile_soft_effective=$(ulimit -Sn)"
        echo "nofile_hard_effective=$(ulimit -Hn)"
        for f in /proc/sys/net/core/somaxconn /proc/sys/net/ipv4/tcp_max_syn_backlog; do
            [[ -r $f ]] && echo "$(basename "$f")=$(cat "$f")"
        done
        env | grep -E '^(PBS_(JOBID|JOBNAME|QUEUE|NODEFILE|O_WORKDIR)|CUDA_VISIBLE_DEVICES|NVIDIA_VISIBLE_DEVICES)=' \
            | sort || true
    } > "$RESULT/host.txt"

    for name in \
        MODEL BASELINE_COMMIT DTYPE \
        MAX_MODEL_LEN MAX_BATCHED_TOKENS \
        MAX_NUM_SEQS PREFILL_MAX_NUM_SEQS DECODE_MAX_NUM_SEQS \
        GPU_MEMORY_UTILIZATION \
        PREFILL_GPU DECODE_GPU \
        UCX_TLS UCX_NET_DEVICES \
        SATURATION_WORKLOADS SATURATION_SEED SATURATION_REPETITIONS \
        OUTPUT_LEN WARMUP_OUTPUT_LEN \
        VLLM_LOGGING_LEVEL SERVER_STARTUP_TIMEOUT BENCHMARK_TIMEOUT \
        GPU_SAMPLE_INTERVAL_MS PREFILL_PORT DECODE_PORT PROXY_PORT
    do
        printf '%s=%q\n' "$name" "${!name-}"
    done > "$RESULT/config.env"
    echo 'ARRIVAL_MODE=all-at-once' >> "$RESULT/config.env"

    (
        cd "$WORKLOADS"
        sha256sum -c dataset_checksums.sha256
    ) > "$RESULT/dataset-checksums.txt"
}

CHILD=""
forward_signal() {
    if [[ -n $CHILD ]]; then
        kill -TERM "$CHILD" 2>/dev/null || true
        wait "$CHILD" 2>/dev/null || true
    fi
    exit "$1"
}
trap 'forward_signal 130' INT
trap 'forward_signal 143' TERM

record_metadata

failures=()
for workload in $SATURATION_WORKLOADS; do
    for rep in $SATURATION_REPETITIONS; do
        bash "$SELF" --repetition "$RESULT" "$workload" "$SATURATION_SEED" "$rep" &
        CHILD=$!
        rc=0
        wait "$CHILD" || rc=$?
        CHILD=""
        if (( rc != 0 )); then
            echo "Repetition ${workload} ${rep} failed (exit $rc)" >&2
            failures+=("${workload}-saturation-seed${SATURATION_SEED}-${rep} exit=$rc")
        fi
    done
done

if (( ${#failures[@]} )); then
    printf '%s\n' "${failures[@]}" > "$RESULT/failed-repetitions.txt"
fi

analysis_rc=0
# shellcheck disable=SC2086  # repetition and workload lists are word-split
"$WORKLOAD_PYTHON" "$ROOT/analysis/analyze_saturation.py" \
    --results-dir "$RESULT" \
    --expected-output-len "$OUTPUT_LEN" \
    --seed "$SATURATION_SEED" \
    --required-repetitions $SATURATION_REPETITIONS \
    --required-workloads $SATURATION_WORKLOADS \
    | tee "$RESULT/saturation-analysis.txt" || analysis_rc=$?

if (( ${#failures[@]} || analysis_rc )); then
    echo 'Saturation calibration finished with invalid or failed repetitions' >&2
    exit 1
fi
touch "$RESULT/FINISHED"
echo "All saturation repetitions completed"
