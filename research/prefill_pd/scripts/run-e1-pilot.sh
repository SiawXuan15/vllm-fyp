#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# E1 mixed-mode pilot and diagnostic runner: executes one frozen plan
# (configs/e1-pilot-plan.json or configs/e1-diagnostic-plan.json) with fresh
# servers for every run, mirroring B0's official per-attempt procedure.
#
# Usage: PLAN=... EXPECTED_E1_COMMIT=<40-hex> EXPECTED_B0_COMMIT=<40-hex> \
#        run-e1-pilot.sh OUTPUT_ROOT
#
# Frozen B0 inputs are read, never written, from the B0 checkout B0_REPO and
# verified against its official manifest: traces, datasets, benchmark client,
# research proxy and serve-b0.sh (used unchanged for the compiled B0 anchor).
# OUTPUT_ROOT must be named after the plan and must not be inside the official
# B0 campaign. Attempts go to OUTPUT_ROOT/runs/<arm>/<run>/attempt-NN-<job>;
# nothing is overwritten. Runs with a valid attempt are skipped on resubmission.
#
# Run types: benchmark (timed; the probe, DEBUG logging and CUDA-graph
# metrics are never enabled), activation (the probe records E1 activation on
# the prefill worker and both workers log CUDA-graph runtime modes; results are
# not timed measurements) and memory (prefill worker startup only, DEBUG
# logging, for the memory-profiling breakdown).
#
# Every arm, the B0 anchor included, starts fresh servers per run with its own
# compile cache OUTPUT_ROOT/vllm-cache/<arm>, so no arm reuses another arm's or
# the official campaign's torch.compile artifacts and the shared cache is never
# written. Compilation and CUDA-graph capture happen at startup, before the
# warm-up and the timed window; the analyzer flags any compile activity logged
# inside the window (log-offsets-at-benchmark-start.json).
#
# The B0 checkout may be newer than the official campaign commit
# B0_CAMPAIGN_COMMIT only if no benchmark path differs (BENCHMARK_PATHS); both
# commits are recorded with every job and attempt.

set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
E1_ROOT="$(dirname "$SCRIPTS")"
SELF="$SCRIPTS/run-e1-pilot.sh"
E1_SERVE="${E1_PILOT_E1_SERVE:-$SCRIPTS/serve-e1.sh}"
PLAN_TOOL="$SCRIPTS/e1_plan.py"
ANALYZE="$E1_ROOT/analysis/analyze_e1_pilot.py"

: "${B0_REPO:?Set B0_REPO to the B0 checkout}"
: "${E1_REPO:?}" "${E1_PY:?}" "${E1_PIN:?}"
: "${PLAN:?Set PLAN to a frozen plan file}"
: "${EXPECTED_E1_COMMIT:?}" "${EXPECTED_B0_COMMIT:?}"
: "${MODEL:?Source b0.env first}" "${BASELINE_COMMIT:?}"
: "${WORKLOAD_PYTHON:?Source official.env first}" "${OUTPUT_LEN:?}"
: "${PREFILL_MAX_NUM_SEQS:?}" "${DECODE_MAX_NUM_SEQS:?}" "${MAX_BATCHED_TOKENS:?}"
: "${MAX_MODEL_LEN:?}" "${GPU_MEMORY_UTILIZATION:?}" "${DTYPE:?}"
: "${PREFILL_GPU:?}" "${DECODE_GPU:?}" "${SERVER_STARTUP_TIMEOUT:?}"
: "${BENCHMARK_TIMEOUT:?}" "${GPU_SAMPLE_INTERVAL_MS:?}"
: "${PREFILL_PORT:?}" "${DECODE_PORT:?}" "${PROXY_PORT:?}"
: "${B0_CAMPAIGN_COMMIT:?Set B0_CAMPAIGN_COMMIT to the official B0 campaign commit}"
export PYTHONDONTWRITEBYTECODE=1
export SERVER_POLL_INTERVAL="${SERVER_POLL_INTERVAL:-5}"
export GPU_IDLE_TIMEOUT="${GPU_IDLE_TIMEOUT:-120}"
export WARMUP_OUTPUT_LEN=128
export ARRIVAL_MODE=timed-frozen-trace
B0_ROOT="$B0_REPO/research/prefill_pd"
B0_SERVE="${E1_PILOT_B0_SERVE:-$B0_ROOT/scripts/serve-b0.sh}"
MANIFEST="$B0_ROOT/configs/official-conditions.json"
WORKLOADS="$B0_ROOT/workloads"

# shellcheck source=/dev/null  # B0's helpers: cleanup, warmup, wait_http, ...
source "$B0_ROOT/scripts/b0-common.sh"

# ---------------------------------------------------------------------------
# Attempt (child process)
# ---------------------------------------------------------------------------

# Benchmark-relevant paths that must equal the official campaign commit.
BENCHMARK_PATHS=(
    vllm csrc cmake CMakeLists.txt setup.py pyproject.toml requirements
    research/prefill_pd/proxy research/prefill_pd/workloads research/prefill_pd/configs
    research/prefill_pd/scripts/serve-b0.sh research/prefill_pd/scripts/b0-common.sh
    research/prefill_pd/scripts/run-b0-official.sh
    research/prefill_pd/analysis/analyze_results.py
    research/prefill_pd/analysis/analyze_official.py
    research/prefill_pd/analysis/error_classification.py
    research/prefill_pd/analysis/analyze_bottlenecks.py
)

mark_shutdown() { mark_offsets "$1" log-offsets-at-shutdown.json; }

# mark_offsets OUT FILE: byte sizes of the server logs, written once.
mark_offsets() {
    local out="$1" file="$2" name sep=""
    [[ -e $out/$file ]] && return 0
    {
        printf '{'
        for name in prefill.log decode.log proxy.log; do
            [[ -e $out/$name ]] || continue
            printf '%s"%s": %s' "$sep" "$name" "$(wc -c < "$out/$name" | tr -d ' ')"
            sep=", "
        done
        printf '}\n'
    } > "$out/$file"
}

# launch ARM ROLE LOG PROBE_DIR CG_METRICS: start one server in its own group.
launch() {
    local arm="$1" role="$2" log="$3" probe_dir="$4" cg_metrics="$5" gpu chunk
    local cache="$E1_CACHE_ROOT/$arm"
    mkdir -p "$cache"
    if [[ $arm == b0 ]]; then
        (cd "$B0_REPO" && VLLM_CACHE_ROOT="$cache" exec setsid bash "$B0_SERVE" "$role") \
            > "$log" 2>&1 &
    else
        gpu=$PREFILL_GPU; chunk=$ARM_CHUNK
        [[ $role == decode ]] && gpu=$DECODE_GPU
        local -a env_args=(
            -u E1_PROBE_DIR -u E1_GPU_MEMORY_UTILIZATION -u E1_PROBE_STEPS
            -u E1_PROBE_MODULES -u E1_CUDAGRAPH_METRICS
            E1_GPU="$gpu" E1_PREFILL_CHUNK_SIZE="$chunk" E1_EXEC_MODE=mixed
            E1_PROXY=research E1_RESEARCH_PROXY="$B0_ROOT/proxy/research_proxy.py"
            E1_SERVED_MODEL_NAME=b0 E1_LAUNCH_RECORD=1
            E1_PREFILL_PORT="$PREFILL_PORT" E1_DECODE_PORT="$DECODE_PORT"
            E1_PROXY_PORT="$PROXY_PORT" MAX_NUM_SEQS="$PREFILL_MAX_NUM_SEQS"
            VLLM_CACHE_ROOT="$cache" E1_CUDAGRAPH_METRICS="$cg_metrics"
        )
        if [[ -n $probe_dir && $role == prefill ]]; then
            env_args+=(E1_PROBE_DIR="$probe_dir")
        fi
        env "${env_args[@]}" setsid bash "$E1_SERVE" "$role" > "$log" 2>&1 &
    fi
    PIDS+=("$!")
}

run_attempt() {
    local out="$1" type="$2" arm="$3" cid="$4" workload="$5" trace="$6"
    local prefill_pid decode_pid proxy_pid probe_dir=""

    ATTEMPT_OUT="$out"
    exec > >(tee -a "$out/console.log") 2>&1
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

    echo "=== $type run: arm=$arm condition=$cid ($(basename "$out")) ==="
    date --iso-8601=seconds > "$out/started-at.txt"
    check_ports
    wait_gpus_idle "$out/gpu-state-before-start.csv"

    if [[ $type == memory ]]; then
        # DEBUG logging prints vLLM's MemoryProfilingResult; startup only.
        VLLM_LOGGING_LEVEL=DEBUG launch "$arm" prefill "$out/prefill.log" "" 0
        prefill_pid=${PIDS[${#PIDS[@]}-1]}
        wait_http "$PREFILL_PORT" /health "$prefill_pid"
        curl -fsS --max-time 15 "http://127.0.0.1:$PREFILL_PORT/metrics" \
            > "$out/prefill-metrics-before.txt"
        mark_shutdown "$out"
        cleanup
        check_ports
        wait_gpus_idle "$out/gpu-state-after-cleanup.csv"
        date --iso-8601=seconds > "$out/finished-at.txt"
        touch "$out/FINISHED"
        return 0
    fi

    local cg_metrics=0
    if [[ $type == activation ]]; then
        probe_dir="$out/probe"
        mkdir "$probe_dir"
        cg_metrics=1
    fi
    launch "$arm" prefill "$out/prefill.log" "$probe_dir" "$cg_metrics"
    prefill_pid=${PIDS[${#PIDS[@]}-1]}
    launch "$arm" decode "$out/decode.log" "" "$cg_metrics"
    decode_pid=${PIDS[${#PIDS[@]}-1]}
    wait_http "$PREFILL_PORT" /health "$prefill_pid"
    wait_http "$DECODE_PORT" /health "$decode_pid"
    launch "$arm" proxy "$out/proxy.log" "" 0
    proxy_pid=${PIDS[${#PIDS[@]}-1]}
    wait_http "$PROXY_PORT" /healthcheck "$proxy_pid"

    warmup "$out"

    cp "$B0_ROOT/$trace" "$out/arrivals.json"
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
    mark_offsets "$out" log-offsets-at-benchmark-start.json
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
    local pid
    for pid in "$prefill_pid" "$decode_pid" "$proxy_pid"; do
        kill -0 "$pid" 2>/dev/null || {
            echo "Server process $pid exited during the benchmark" >&2
            exit 1
        }
    done
    capture_metrics "$out" after
    gpu_snapshot "$out/gpu-state-after-benchmark.csv"
    "$WORKLOAD_PYTHON" "$B0_ROOT/analysis/analyze_results.py" \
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
    (( $# == 7 )) || { echo 'Usage: run-e1-pilot.sh --attempt DIR TYPE ARM COND WL TRACE' >&2; exit 2; }
    run_attempt "$2" "$3" "$4" "$5" "$6" "$7"
    exit 0
fi

# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

(( $# == 1 )) || { echo 'Usage: run-e1-pilot.sh OUTPUT_ROOT' >&2; exit 2; }
[[ $(uname -s) == Linux ]] || { echo 'Linux GPU node required' >&2; exit 1; }
for c in "$EXPECTED_E1_COMMIT" "$EXPECTED_B0_COMMIT" "$B0_CAMPAIGN_COMMIT"; do
    [[ $c =~ ^[0-9a-f]{40}$ ]] || { echo 'Commits must be full 40-character hashes' >&2; exit 1; }
done
[[ $PREFILL_PORT == 8100 && $DECODE_PORT == 8200 && $PROXY_PORT == 8192 ]] || {
    echo 'Ports must match serve-b0.sh (8100/8200/8192)' >&2; exit 1; }
[[ $PREFILL_GPU == GPU-* && $DECODE_GPU == GPU-* && $PREFILL_GPU != "$DECODE_GPU" ]] || {
    echo 'PREFILL_GPU and DECODE_GPU must be distinct GPU UUIDs' >&2; exit 1; }
[[ $PREFILL_MAX_NUM_SEQS == "$DECODE_MAX_NUM_SEQS" ]] || {
    echo 'serve-e1.sh takes one MAX_NUM_SEQS; prefill and decode must match' >&2; exit 1; }
[[ ${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-5} == 5 ]] || {
    echo 'VLLM_HTTP_TIMEOUT_KEEP_ALIVE must be unset or 5' >&2; exit 1; }
[[ -z ${VLLM_LOGGING_LEVEL:-} || $VLLM_LOGGING_LEVEL == INFO ]] || {
    echo 'VLLM_LOGGING_LEVEL must be unset or INFO (memory runs set DEBUG themselves)' >&2
    exit 1; }
[[ -z ${E1_CUDAGRAPH_METRICS:-} ]] || {
    echo 'Unset E1_CUDAGRAPH_METRICS (activation runs set it themselves)' >&2; exit 1; }
[[ -z ${E1_PROBE_DIR:-} && -z ${E1_GPU_MEMORY_UTILIZATION:-} ]] || {
    echo 'Unset E1_PROBE_DIR and E1_GPU_MEMORY_UTILIZATION' >&2; exit 1; }
for tool in setsid timeout nvidia-smi curl sha256sum git; do
    command -v "$tool" >/dev/null || { echo "Missing tool: $tool" >&2; exit 1; }
done

# Both checkouts must be exactly the expected, clean commits.
for spec in "E1 $E1_REPO $EXPECTED_E1_COMMIT" "B0 $B0_REPO $EXPECTED_B0_COMMIT"; do
    read -r label repo want <<< "$spec"
    head=$(git -C "$repo" rev-parse HEAD)
    [[ $head == "$want" ]] || { echo "$label HEAD $head != $want" >&2; exit 1; }
    git -C "$repo" update-index -q --refresh
    git -C "$repo" diff --quiet HEAD -- || {
        echo "$label tracked files differ from HEAD" >&2; exit 1; }
done
[[ $(cd "$(git -C "$E1_ROOT" rev-parse --show-toplevel)" && pwd -P) == "$(cd "$E1_REPO" && pwd -P)" ]] || {
    echo 'This runner must come from E1_REPO' >&2; exit 1; }

# The B0 checkout is benchmark-equivalent to the official campaign commit.
git -C "$B0_REPO" merge-base --is-ancestor "$B0_CAMPAIGN_COMMIT" HEAD || {
    echo "B0 campaign commit $B0_CAMPAIGN_COMMIT is not an ancestor of the B0 HEAD" >&2
    exit 1; }
B0_EQUIVALENCE="$(git -C "$B0_REPO" diff --stat "$B0_CAMPAIGN_COMMIT" HEAD -- "${BENCHMARK_PATHS[@]}")"
[[ -z $B0_EQUIVALENCE ]] || {
    echo "B0 benchmark paths differ from the campaign commit $B0_CAMPAIGN_COMMIT:" >&2
    echo "$B0_EQUIVALENCE" >&2
    exit 1; }

# Frozen B0 configuration from the manifest, as in run-b0-official.sh.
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

raise_nofile_limit 4096

# Manifest, traces, client, proxy, launcher and datasets, as B0's preflight.
"$WORKLOAD_PYTHON" "$B0_ROOT/analysis/analyze_official.py" --manifest "$MANIFEST" \
    --root "$B0_ROOT" --preflight --repetition rep1 > /dev/null
PLAN_TSV="$("$WORKLOAD_PYTHON" "$PLAN_TOOL" verify --manifest "$MANIFEST" --plan "$PLAN")"
[[ -n $PLAN_TSV ]] || { echo 'Empty run plan' >&2; exit 1; }
read_plan() { "$WORKLOAD_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$PLAN" "$1"; }
PLAN_ID=$(read_plan plan)
LABEL=$(read_plan repetition_label)
SEED=$("$WORKLOAD_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["seed"])' "$MANIFEST")
OFFICIAL_ROOT=$("$WORKLOAD_PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["campaign"])' "$MANIFEST")

[[ $(basename "$1") == "$PLAN_ID" ]] || {
    echo "OUTPUT_ROOT must be named $PLAN_ID (got $(basename "$1"))" >&2; exit 1; }
mkdir -p "$1"
OUTPUT_ROOT="$(cd "$1" && pwd -P)"
case "/$OUTPUT_ROOT/" in
    */"$OFFICIAL_ROOT"/*) echo "Refusing to write inside the official campaign $OFFICIAL_ROOT" >&2; exit 1 ;;
esac
if [[ -n ${CAMPAIGN_ROOT:-} && -d $CAMPAIGN_ROOT ]]; then
    official="$(cd "$CAMPAIGN_ROOT" && pwd -P)"
    case "$OUTPUT_ROOT/" in
        "$official"/*) echo "Refusing to write inside CAMPAIGN_ROOT" >&2; exit 1 ;;
    esac
fi
if [[ -e $OUTPUT_ROOT/pilot.json ]]; then
    "$WORKLOAD_PYTHON" - "$OUTPUT_ROOT/pilot.json" "$PLAN_ID" <<'PY'
import json
import sys

found = json.load(open(sys.argv[1])).get("plan")
if found != sys.argv[2]:
    raise SystemExit(f"Output root belongs to plan {found!r}, not {sys.argv[2]!r}")
PY
else
    [[ -z $(ls -A "$OUTPUT_ROOT") ]] || {
        echo "$OUTPUT_ROOT is not empty and has no pilot.json" >&2; exit 1; }
    printf '{"plan": "%s", "created": "%s"}\n' "$PLAN_ID" "$(date --iso-8601=seconds)" \
        > "$OUTPUT_ROOT/pilot.json"
fi
export E1_CACHE_ROOT="$OUTPUT_ROOT/vllm-cache"
JOB_ID="${PBS_JOBID:-local-$(date +%Y%m%dT%H%M%S)-$$}"
JOB_DIR="$OUTPUT_ROOT/jobs/$JOB_ID"
mkdir -p "$OUTPUT_ROOT/runs" "$OUTPUT_ROOT/jobs"
mkdir "$JOB_DIR"

CONFIG_NAMES=(
    MODEL BASELINE_COMMIT DTYPE MAX_MODEL_LEN MAX_BATCHED_TOKENS
    PREFILL_MAX_NUM_SEQS DECODE_MAX_NUM_SEQS GPU_MEMORY_UTILIZATION
    PREFILL_GPU DECODE_GPU UCX_TLS UCX_NET_DEVICES
    OUTPUT_LEN WARMUP_OUTPUT_LEN ARRIVAL_MODE
    VLLM_LOGGING_LEVEL SERVER_STARTUP_TIMEOUT SERVER_POLL_INTERVAL
    GPU_IDLE_TIMEOUT BENCHMARK_TIMEOUT VLLM_HTTP_TIMEOUT_KEEP_ALIVE
    GPU_SAMPLE_INTERVAL_MS PREFILL_PORT DECODE_PORT PROXY_PORT
    EXPECTED_E1_COMMIT EXPECTED_B0_COMMIT B0_CAMPAIGN_COMMIT PLAN_ID
    ARM RUN_TYPE ARM_EXEC_MODE ARM_CHUNK ARM_PROBE E1_CACHE_ROOT
)
write_config() {
    local name
    for name in "${CONFIG_NAMES[@]}"; do
        printf '%s=%q\n' "$name" "${!name-}"
    done > "$1"
}

record_job_metadata() {
    git -C "$E1_REPO" rev-parse HEAD > "$JOB_DIR/e1-commit.txt"
    git -C "$E1_REPO" status --porcelain --untracked-files=no > "$JOB_DIR/e1-status.txt"
    git -C "$B0_REPO" rev-parse HEAD > "$JOB_DIR/b0-commit.txt"
    git -C "$B0_REPO" status --porcelain --untracked-files=no > "$JOB_DIR/b0-status.txt"
    printf '%s\n' "$B0_CAMPAIGN_COMMIT" > "$JOB_DIR/b0-campaign-commit.txt"
    {
        echo "b0_head=$(git -C "$B0_REPO" rev-parse HEAD)"
        echo "b0_campaign_commit=$B0_CAMPAIGN_COMMIT"
        echo "campaign_is_ancestor=true"
        echo "benchmark_paths_identical=true"
        printf 'path=%s\n' "${BENCHMARK_PATHS[@]}"
    } > "$JOB_DIR/b0-benchmark-equivalence.txt"
    cp "$PLAN" "$JOB_DIR/plan.json"
    cp "$MANIFEST" "$JOB_DIR/official-conditions.json"
    printf '%s\n' "$PLAN_TSV" > "$JOB_DIR/plan.tsv"
    ARM="" RUN_TYPE="" ARM_EXEC_MODE="" ARM_CHUNK="" ARM_PROBE="" \
        write_config "$JOB_DIR/config.env"
    "$WORKLOAD_PYTHON" -m pip freeze > "$JOB_DIR/workload-environment.txt" 2>/dev/null || true
    "$E1_PY" -c 'from importlib.metadata import version; print(version("vllm"))' \
        > "$JOB_DIR/vllm-version.txt" 2>/dev/null || true
    nvidia-smi -q > "$JOB_DIR/gpu-info.txt"
    nvidia-smi topo -m > "$JOB_DIR/gpu-topology.txt"
    nvidia-smi --query-gpu=index,uuid,name,pci.bus_id,driver_version,memory.total \
        --format=csv > "$JOB_DIR/gpu-inventory.csv"
    {
        echo "hostname=$(hostname)"
        echo "started=$(date --iso-8601=seconds)"
        env | grep -E '^(PBS_(JOBID|JOBNAME|QUEUE)|CUDA_VISIBLE_DEVICES)=' | sort || true
    } > "$JOB_DIR/host.txt"
    (cd "$WORKLOADS" && sha256sum -c dataset_checksums.sha256) \
        > "$JOB_DIR/dataset-checksums.txt"
    "$WORKLOAD_PYTHON" - "$B0_ROOT" "$MANIFEST" > "$JOB_DIR/code-sha256.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

b0, manifest = (Path(p) for p in sys.argv[1:])
files = json.load(open(manifest))["code_sha256"]
print(json.dumps({rel: hashlib.sha256((b0 / rel).read_bytes()).hexdigest()
                  for rel in files}, indent=2))
PY
    "$WORKLOAD_PYTHON" - "$E1_ROOT" "$B0_ROOT" > "$JOB_DIR/e1-code-sha256.json" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

e1, b0 = (Path(p) for p in sys.argv[1:])
files = {
    "e1:scripts/serve-e1.sh": e1 / "scripts/serve-e1.sh",
    "e1:scripts/run-e1-pilot.sh": e1 / "scripts/run-e1-pilot.sh",
    "e1:scripts/e1_worker_probe.py": e1 / "scripts/e1_worker_probe.py",
    "e1:scripts/e1_plan.py": e1 / "scripts/e1_plan.py",
    "b0:scripts/b0-common.sh": b0 / "scripts/b0-common.sh",
}
print(json.dumps({k: hashlib.sha256(p.read_bytes()).hexdigest()
                  for k, p in files.items()}, indent=2))
PY
}

new_attempt_dir() {
    local run_dir="$1" n
    mkdir -p "$run_dir"
    n=$(find "$run_dir" -mindepth 1 -maxdepth 1 -type d -name 'attempt-*' | wc -l)
    printf '%s/attempt-%02d-%s' "$run_dir" "$((n + 1))" "$JOB_ID"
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
printf 'position\trun\tattempt\tstatus\texit_code\n' > "$JOB_DIR/runs.tsv"
arm_field() { "$WORKLOAD_PYTHON" -c 'import json,sys; v=json.load(open(sys.argv[1]))["arms"][sys.argv[2]][sys.argv[3]]; print(str(v).lower() if isinstance(v,bool) else v)' "$PLAN" "$1" "$2"; }

invalid=0
while IFS=$'\t' read -r -u 3 position type arm cid workload trace _requests; do
    if [[ $type == memory ]]; then
        run="memory-$position"
    else
        run="${cid}-seed${SEED}-${LABEL}"
    fi
    run_dir="$OUTPUT_ROOT/runs/$arm/$run"
    existing="$("$WORKLOAD_PYTHON" "$ANALYZE" --b0-root "$B0_ROOT" --plan "$PLAN" \
        --first-valid "$run_dir")"
    if [[ -n $existing ]]; then
        echo "Skipping $arm/$run: valid attempt $(basename "$existing") exists"
        printf '%s\t%s/%s\t%s\tskipped-existing-valid\t-\n' "$position" "$arm" "$run" \
            "$(basename "$existing")" >> "$JOB_DIR/runs.tsv"
        continue
    fi
    out="$(new_attempt_dir "$run_dir")"
    mkdir "$out"
    # shellcheck disable=SC2034  # written by write_config via ${!name}
    ARM=$arm RUN_TYPE=$type ARM_EXEC_MODE=$(arm_field "$arm" exec_mode)
    # shellcheck disable=SC2034
    ARM_CHUNK=$(arm_field "$arm" chunk) ARM_PROBE=$(arm_field "$arm" probe)
    export ARM_CHUNK
    write_config "$out/config.env"
    if [[ $arm == b0 ]]; then
        cp "$JOB_DIR/b0-commit.txt" "$out/git-commit.txt"
        cp "$JOB_DIR/b0-status.txt" "$out/git-status.txt"
    else
        cp "$JOB_DIR/e1-commit.txt" "$out/git-commit.txt"
        cp "$JOB_DIR/e1-status.txt" "$out/git-status.txt"
    fi
    for f in dataset-checksums.txt code-sha256.json e1-code-sha256.json \
             b0-benchmark-equivalence.txt; do
        cp "$JOB_DIR/$f" "$out/$f"
    done
    "$WORKLOAD_PYTHON" - "$out/attempt.json" <<PY
import json
import sys

json.dump({
    "run_id": "$run",
    "plan": "$PLAN_ID",
    "position": $position,
    "type": "$type",
    "arm": "$arm",
    "condition": None if "$type" == "memory" else "$cid",
    "workload": None if "$type" == "memory" else "$workload",
    "repetition": "$LABEL",
    "seed": $SEED,
    "attempt": "$(basename "$out")",
    "job_id": "$JOB_ID",
    "trace": None if "$type" == "memory" else "$trace",
    "e1_commit": "$EXPECTED_E1_COMMIT",
    "b0_commit": "$EXPECTED_B0_COMMIT",
    "b0_campaign_commit": "$B0_CAMPAIGN_COMMIT",
}, open(sys.argv[1], "x"), indent=2)
PY
    rc=0
    bash "$SELF" --attempt "$out" "$type" "$arm" "$cid" "$workload" "$trace" &
    CHILD=$!
    wait "$CHILD" || rc=$?
    CHILD=""
    vrc=0
    "$WORKLOAD_PYTHON" "$ANALYZE" --b0-root "$B0_ROOT" --plan "$PLAN" \
        --validate-attempt "$out" --write | tee "$out/validation.txt" || vrc=$?
    if (( rc != 0 || vrc != 0 )); then
        invalid=1
        status=execution-invalid
    else
        status=execution-valid
    fi
    printf '%s\t%s/%s\t%s\t%s\t%s\n' "$position" "$arm" "$run" "$(basename "$out")" \
        "$status" "$rc" >> "$JOB_DIR/runs.tsv"
done 3<<< "$PLAN_TSV"

"$WORKLOAD_PYTHON" "$ANALYZE" --b0-root "$B0_ROOT" --plan "$PLAN" \
    --root "$OUTPUT_ROOT" --output "$JOB_DIR/analysis" | tee "$JOB_DIR/analysis.txt" || invalid=1
date --iso-8601=seconds > "$JOB_DIR/finished-at.txt"
if (( invalid )); then
    echo "Job $JOB_ID finished with invalid runs or analysis errors; resubmit to retry" >&2
    exit 1
fi
touch "$JOB_DIR/FINISHED"
echo "Job $JOB_ID: every run of $PLAN_ID has a valid attempt"
