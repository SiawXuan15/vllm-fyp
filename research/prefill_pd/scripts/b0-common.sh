# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Shared process, server and GPU helpers for B0 benchmark runners. Sourced,
# not executed. Copied from saturate-b0.sh, which is left unchanged so the
# runner behind the authoritative saturation results stays byte-identical.
#
# Expects: WORKLOAD_PYTHON, PREFILL_PORT, DECODE_PORT, PROXY_PORT,
# PREFILL_GPU, DECODE_GPU, SERVER_STARTUP_TIMEOUT, SERVER_POLL_INTERVAL,
# GPU_IDLE_TIMEOUT.

PIDS=()
MONITOR_PID=""
BENCH_PID=""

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

# Terminate every started process group; fail if any group survives.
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

# wait_http PORT PATH PID: poll until the endpoint answers or the process dies.
wait_http() {
    local port="$1" path="$2" pid="$3"
    local deadline=$((SECONDS + SERVER_STARTUP_TIMEOUT))
    while (( SECONDS < deadline )); do
        if curl -fsS --max-time 3 "http://127.0.0.1:$port$path" >/dev/null 2>&1; then
            echo "Server on port $port ready"
            return 0
        fi
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "Server on port $port exited" >&2
            return 1
        fi
        sleep "$SERVER_POLL_INTERVAL"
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
    local out="$1" deadline=$((SECONDS + GPU_IDLE_TIMEOUT)) apps busy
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

# Identical to calibrate-b0.sh and saturate-b0.sh: 128 tokens, unrelated prompt.
warmup() {
    local out="$1"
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

# Raise the soft open-file limit (never lower it) and require >= $1.
raise_nofile_limit() {
    local minimum="$1" target
    NOFILE_SOFT_INITIAL=$(ulimit -Sn)
    NOFILE_HARD_INITIAL=$(ulimit -Hn)
    if [[ $NOFILE_SOFT_INITIAL != unlimited ]]; then
        target=$NOFILE_HARD_INITIAL
        [[ $target != unlimited ]] || target=65536
        (( NOFILE_SOFT_INITIAL >= target )) || ulimit -Sn "$target"
    fi
    [[ $(ulimit -Sn) == unlimited ]] || (( $(ulimit -Sn) >= minimum )) || {
        echo "Open-file limit soft=$(ulimit -Sn) hard=$(ulimit -Hn) < $minimum" >&2
        return 1
    }
}
