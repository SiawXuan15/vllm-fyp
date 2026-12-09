#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

set -euo pipefail

REPO="$(git rev-parse --show-toplevel)"
ROOT="$REPO/research/prefill_pd"
WORKLOADS="$ROOT/workloads"
SERVE="$ROOT/scripts/serve-b0.sh"

: "${1:?Usage: calibrate-b0.sh NEW_RESULT_DIR}"
: "${MODEL:?Source b0.env first}"
: "${WORKLOAD_PYTHON:?Source calibration.env first}"
: "${WL1_QPS_VALUES?Set WL1_QPS_VALUES (empty to skip)}"
: "${WL2_QPS_VALUES?Set WL2_QPS_VALUES (empty to skip)}"
[[ -n ${WL1_QPS_VALUES//[[:space:]]/} || -n ${WL2_QPS_VALUES//[[:space:]]/} ]] || {
    echo "At least one workload is required" >&2
    exit 1
}
export PREFILL_MAX_NUM_SEQS="${PREFILL_MAX_NUM_SEQS:-${MAX_NUM_SEQS:?}}"
export DECODE_MAX_NUM_SEQS="${DECODE_MAX_NUM_SEQS:-${MAX_NUM_SEQS:?}}"
: "${ARRIVAL_SEED:?}"
: "${OUTPUT_LEN:?}"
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
for value in "$OUTPUT_LEN" "$PREFILL_MAX_NUM_SEQS" "$DECODE_MAX_NUM_SEQS"; do
    [[ $value =~ ^[1-9][0-9]*$ ]] || { echo "Invalid positive integer: $value" >&2; exit 1; }
done
(( OUTPUT_LEN >= 2 )) || { echo "TPOT requires at least two output tokens" >&2; exit 1; }
export WARMUP_OUTPUT_LEN=128
for tool in uv setsid timeout nvidia-smi curl; do
    command -v "$tool" >/dev/null
done
mkdir "$1"
RESULT="$(cd "$1" && pwd)"

cd "$REPO"

PIDS=()
MONITOR_PID=""

stop_monitor() {
    if [[ -n "$MONITOR_PID" ]]; then
        kill "$MONITOR_PID" 2>/dev/null || true
        wait "$MONITOR_PID" 2>/dev/null || true
        MONITOR_PID=""
    fi
}

cleanup() {
    local pid deadline alive
    stop_monitor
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
            echo 'Server process group still exists; refusing next condition' >&2
            return 1
        fi
        sleep 1
    done
    PIDS=()
}

on_exit() {
    local rc=$?
    trap - EXIT
    cleanup || rc=1
    exit "$rc"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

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
    local port="$1"
    local pid="$2"
    local deadline=$((SECONDS + SERVER_STARTUP_TIMEOUT))

    while (( SECONDS < deadline )); do
        if curl -fsS --max-time 3 \
            "http://127.0.0.1:$port/health" \
            > /dev/null 2>&1; then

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

record_metadata() {
    git rev-parse HEAD > "$RESULT/git-commit.txt"

    git status --porcelain > "$RESULT/git-status.txt"

    "$WORKLOAD_PYTHON" -m pip freeze \
        > "$RESULT/workload-environment.txt"

    uv pip freeze --python "$REPO/.venv/bin/python" \
        > "$RESULT/vllm-environment.txt"

    .venv/bin/python -c 'from importlib.metadata import version; print(version("vllm"))' \
        > "$RESULT/vllm-version.txt"

    nvidia-smi -q > "$RESULT/gpu-info.txt"

    nvidia-smi topo -m > "$RESULT/gpu-topology.txt"

    for name in \
        MODEL BASELINE_COMMIT DTYPE \
        MAX_MODEL_LEN MAX_BATCHED_TOKENS \
        MAX_NUM_SEQS PREFILL_MAX_NUM_SEQS DECODE_MAX_NUM_SEQS \
        GPU_MEMORY_UTILIZATION \
        PREFILL_GPU DECODE_GPU \
        UCX_TLS UCX_NET_DEVICES \
        WL1_QPS_VALUES WL2_QPS_VALUES \
        ARRIVAL_SEED OUTPUT_LEN WARMUP_OUTPUT_LEN \
        VLLM_LOGGING_LEVEL SERVER_STARTUP_TIMEOUT BENCHMARK_TIMEOUT \
        GPU_SAMPLE_INTERVAL_MS PREFILL_PORT DECODE_PORT PROXY_PORT
    do
        printf '%s=%q\n' "$name" "${!name}"
    done > "$RESULT/config.env"

    (
        cd "$WORKLOADS"
        sha256sum -c dataset_checksums.sha256
    ) > "$RESULT/dataset-checksums.txt"
}

capture_metrics() {
    local out="$1"
    local stage="$2"

    curl -fsS --max-time 15 \
        "http://127.0.0.1:$PREFILL_PORT/metrics" \
        > "$out/prefill-metrics-${stage}.txt"

    curl -fsS --max-time 15 \
        "http://127.0.0.1:$DECODE_PORT/metrics" \
        > "$out/decode-metrics-${stage}.txt"
}

warmup() {
    local out="$1"

    # Keep the warm-up identical across timed output-length comparisons.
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

run_condition() {
    local workload="$1"
    local qps
    qps=$("$WORKLOAD_PYTHON" -c 'import sys; print(format(float(sys.argv[1]), "g"))' "$2")
    local out="$RESULT/${workload}-qps${qps}-seed${ARRIVAL_SEED}"
    local prefill_pid decode_pid proxy_pid
    local arrival_file

    mkdir "$out"

    echo
    echo "======================================"
    echo "Workload: $workload"
    echo "Target QPS: $qps"
    echo "Started: $(date)"
    echo "======================================"

    check_ports

    setsid bash "$SERVE" prefill \
        > "$out/prefill.log" 2>&1 &

    prefill_pid=$!
    PIDS+=("$prefill_pid")

    setsid bash "$SERVE" decode \
        > "$out/decode.log" 2>&1 &

    decode_pid=$!
    PIDS+=("$decode_pid")

    wait_server "$PREFILL_PORT" "$prefill_pid"
    wait_server "$DECODE_PORT" "$decode_pid"

    setsid bash "$SERVE" proxy \
        > "$out/proxy.log" 2>&1 &

    proxy_pid=$!
    PIDS+=("$proxy_pid")

    sleep 10
    kill -0 "$proxy_pid"

    warmup "$out"

    "$WORKLOAD_PYTHON" -u \
        "$WORKLOADS/request_arrivals.py" \
        --workload "$workload" \
        --qps "$qps" \
        --seed "$ARRIVAL_SEED" \
        | tee "$out/arrival-generation.log"

    arrival_file="$WORKLOADS/generated"
    arrival_file+="/${workload}_arrivals_qps${qps}_seed${ARRIVAL_SEED}.json"

    cp "$arrival_file" "$out/arrivals.json"

    capture_metrics "$out" before

    nvidia-smi \
        --query-gpu=timestamp,uuid,memory.used,utilization.gpu \
        --format=csv \
        -lms "$GPU_SAMPLE_INTERVAL_MS" \
        > "$out/gpu-samples.csv" &

    MONITOR_PID=$!

    local benchmark_rc=0
    timeout --kill-after=15s "$BENCHMARK_TIMEOUT" \
        "$WORKLOAD_PYTHON" -u \
        "$WORKLOADS/benchmark_pdd.py" \
        --dataset "$WORKLOADS/generated/${workload}.json" \
        --arrivals "$out/arrivals.json" \
        --output "$out/result.json" \
        --model b0 \
        --output-len "$OUTPUT_LEN" \
        --url "http://127.0.0.1:$PROXY_PORT/v1/completions" \
        | tee "$out/benchmark.log" || benchmark_rc=$?

    stop_monitor
    printf '%s\n' "$benchmark_rc" > "$out/benchmark-exit-code.txt"
    if (( benchmark_rc != 0 )); then
        echo "Benchmark aborted (exit $benchmark_rc); retaining incomplete logs" >&2
        touch "$out/INCOMPLETE"
        return "$benchmark_rc"
    fi

    capture_metrics "$out" after

    "$WORKLOAD_PYTHON" \
        "$ROOT/analysis/analyze_results.py" \
        --results "$out/result.json" \
        | tee "$out/analysis.txt"

    cleanup
    check_ports

    touch "$out/FINISHED"

    echo "Condition completed: $(date)"
}

record_metadata

read -r -a wl1_rates <<< "$WL1_QPS_VALUES"
read -r -a wl2_rates <<< "$WL2_QPS_VALUES"

for qps in "${wl1_rates[@]}"; do
    run_condition wl1 "$qps"
done

for qps in "${wl2_rates[@]}"; do
    run_condition wl2 "$qps"
done

touch "$RESULT/FINISHED"

echo "All calibration conditions completed"