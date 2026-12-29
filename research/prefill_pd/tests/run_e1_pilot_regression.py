#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501  (embedded stub scripts and one-line check tables)
"""End-to-end regression test of the E1 mixed-mode pilot runner and analyzer.

Builds a stub B0 checkout with B0's own regression harness (frozen manifest,
traces, client, research proxy, CPU stub servers) and a stub E1 checkout with
this branch's run-e1-pilot.sh, e1_plan.py and analyze_e1_pilot.py, then runs
the real runner against stub launchers. Needs bash, git, curl, perl and the
workload Python. Ports 8100, 8200 and 8192 must be free.

    python research/prefill_pd/tests/run_e1_pilot_regression.py \\
        --b0-repo ~/vllm --workdir NEW_DIR
"""

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
E1_SRC = HERE.parent
E1_FILES = (
    "scripts/run-e1-pilot.sh",
    "scripts/serve-e1.sh",
    "scripts/e1_worker_probe.py",
    "scripts/e1_plan.py",
    "analysis/analyze_e1_pilot.py",
    "analysis/compare_e1_correctness.py",
)
RESULTS: list[tuple[str, bool]] = []

DEBUG_LINES = r"""
if [[ ${VLLM_LOGGING_LEVEL:-} == DEBUG ]]; then
  echo "DEBUG Memory profiling takes 3.21 seconds. Total non KV cache memory: 17.50GiB; torch peak memory increase: ${PEAK}GiB; total consumed (from mem_get_info): 18.10GiB; weights memory: 14.99GiB."
fi
echo "INFO Model loading took 14.99 GiB memory and 5.1 seconds"
echo "INFO Available KV cache memory: ${AVAIL} GiB"
echo "INFO GPU KV cache size: ${KVTOK} tokens"
"""

# compiled ROLE: startup lines of a compiled worker, cold or warm compile cache;
# --cudagraph-metrics tables every second while the server runs.
COMPILE_LINES = r"""
compiled_start() {
  echo "INFO Dynamo bytecode transform time: 2.10 s"
  if [[ -e $VLLM_CACHE_ROOT/stub-$1 ]]; then
    echo "INFO Directly load the compiled graph(s) for compile range (1, 8192) from the cache, took 0.900 s"
  else
    echo "INFO Compiling a graph for compile range (1, 8192) takes 11.20 s"
    mkdir -p "$VLLM_CACHE_ROOT"; touch "$VLLM_CACHE_ROOT/stub-$1"
  fi
  echo "INFO Graph capturing finished in 6 secs, took 0.52 GiB"
}
cudagraph_tables() {
  ( while sleep 1; do
      printf '**CUDAGraph Stats:**\n| Unpadded Tokens | Padded Tokens | Num Paddings | Runtime Mode | Count |\n|---|---|---|---|---|\n| 3 | 4 | 1 | %s | 50 |\n' "$1"
    done ) &
}
"""

B0_SERVE = (
    r"""#!/usr/bin/env bash
set -euo pipefail
unset STUB_EAGER
case "$1" in prefill) port=8100 ;; decode) port=8200 ;; proxy) port=8192 ;; *) exit 2 ;; esac
if [[ $1 == proxy ]]; then exec "$STUB_PYTHON" -u "$STUB_SERVER" proxy "$port"; fi
PEAK=1.29 AVAIL=16.40 KVTOK=134,144
"""
    + DEBUG_LINES
    + COMPILE_LINES
    + r"""compiled_start "$1"
exec "$STUB_PYTHON" -u "$STUB_SERVER" "$1" "$port"
"""
)

E1_SERVE = (
    r"""#!/usr/bin/env bash
set -euo pipefail
role=$1
case $role in prefill) port=$E1_PREFILL_PORT ;; decode) port=$E1_DECODE_PORT ;;
  proxy) port=$E1_PROXY_PORT ;; *) exit 2 ;; esac
if [[ $role == proxy ]]; then
  echo "E1_LAUNCH {\"role\":\"proxy\",\"proxy\":\"${STUB_PROXY_KIND:-$E1_PROXY}\"}"
  exec "$STUB_PYTHON" -u "$STUB_SERVER" proxy "$port"
fi
unset STUB_EAGER
eager=false chunk=0 probe=false
if [[ $role == prefill ]]; then
  eager=true; chunk=${STUB_CHUNK_OVERRIDE:-$E1_PREFILL_CHUNK_SIZE}; export STUB_EAGER=1
  if [[ -n ${E1_PROBE_DIR:-} || -n ${STUB_FORCE_PROBE:-} ]]; then probe=true; fi
fi
if [[ $role == decode && -n ${STUB_DECODE_EAGER:-} ]]; then eager=true; export STUB_EAGER=1; fi
printf 'E1_LAUNCH {"role":"%s","exec_mode":"%s","enforce_eager":%s,"chunk":%s,' \
  "$role" "$E1_EXEC_MODE" "$eager" "$chunk"
printf '"proxy":"%s","served_model_name":"%s","probe":%s,"probe_steps":"0",' \
  "$E1_PROXY" "$E1_SERVED_MODEL_NAME" "$probe"
printf '"probe_modules":"1","gpu_memory_utilization":"%s","max_num_seqs":"%s",' \
  "$GPU_MEMORY_UTILIZATION" "$MAX_NUM_SEQS"
printf '"cache_root":"%s","cudagraph_metrics":"%s","logging_level":"%s"}\n' \
  "$VLLM_CACHE_ROOT" "${E1_CUDAGRAPH_METRICS:-0}" "${VLLM_LOGGING_LEVEL:-}"
PEAK=1.29 AVAIL=16.40 KVTOK=134,144
if (( chunk > 0 )); then PEAK=1.02 AVAIL=16.67 KVTOK=136,320; fi
"""
    + DEBUG_LINES
    + COMPILE_LINES
    + r"""if [[ $role == decode && -z ${STUB_DECODE_NO_COMPILE:-} ]]; then compiled_start "$role"; fi
if [[ $role == prefill && -n ${STUB_PREFILL_COMPILED:-} ]]; then compiled_start "$role"; fi
if [[ ${E1_CUDAGRAPH_METRICS:-0} == 1 ]]; then
  if [[ $role == decode ]]; then cudagraph_tables FULL; else cudagraph_tables NONE; fi
fi
if [[ $role == prefill && -n ${E1_PROBE_DIR:-} ]]; then
  "$STUB_PYTHON" "$STUB_PROBE" "$E1_PROBE_DIR" "$chunk" &
fi
exec "$STUB_PYTHON" -u "$STUB_SERVER" "$role" "$port"
"""
)

PROBE_SIDECAR = r"""
import json, os, sys, time
d, chunk = sys.argv[1], int(sys.argv[2])
with open(os.path.join(d, f"prefill-{os.getpid()}.jsonl"), "a", buffering=1) as f:
    f.write(json.dumps({"kind": "exec", "t0": time.time(), "enforce_eager": True,
        "compilation_mode": "NONE", "cudagraph_mode": "NONE",
        "hybrid_prefill_chunk_size": chunk}) + "\n")
    i = 0
    while True:
        rows = (100, 4300, 8192)[i % 3]
        i += 1
        active = chunk > 0 and rows > chunk
        split = [min(chunk, rows - o) for o in range(0, rows, chunk)] if active else [rows]
        t = time.time()
        f.write(json.dumps({"t0": t, "t1": t, "mlp_calls": 32,
            "chunked_calls": 32 if active else 0, "unchunked_over_limit": 0,
            "chunk_sizes": [chunk], "mlp_rows": [rows], "max_gate_up_rows": max(split),
            "gate_up_rows_first": split, "mlp_layers": 32,
            "mlp_order_sequential": True}) + "\n")
        f.write(json.dumps({"kind": "step", "t0": t, "t1": t, "tokens": rows,
            "requests": 1}) + "\n")
        time.sleep(0.05)
"""


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}: {name}" + (f" ({detail})" if detail else ""))
    return ok


def executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(0o755)


def fingerprint(root: Path) -> dict:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and ".git" not in p.relative_to(root).parts
    }


def load_b0_harness(b0_repo: Path):
    sys.dont_write_bytecode = True
    path = b0_repo / "research/prefill_pd/tests/run_official_regression.py"
    spec = importlib.util.spec_from_file_location("b0_harness", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class E1Stub:
    def __init__(self, work: Path, python: str, h) -> None:
        self.h = h
        self.python = python
        self.repo = work / "e1"
        self.root = self.repo / "research/prefill_pd"
        self.stubs = work / "e1-stubs"
        self.results = work / "results"

    def git(self, *args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def setup(self) -> None:
        for rel in E1_FILES:
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(E1_SRC / rel, dst)
        (self.root / "configs").mkdir(parents=True, exist_ok=True)
        manifest = self.h.root / "configs/official-conditions.json"
        for kind, seed in (("pilot", 1), ("diagnostic", 2)):
            subprocess.run(
                [self.python, "-I", str(self.root / "scripts/e1_plan.py"), "generate",
                 "--manifest", str(manifest), "--kind", kind, "--seed", str(seed),
                 "--output", str(self.root / f"configs/e1-{kind}-plan.json")],
                check=True, capture_output=True,
            )  # fmt: skip
        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.git("config", "user.email", "stub@example.invalid")
        self.git("config", "user.name", "stub")
        self.git("add", "-A")
        self.git("commit", "-qm", "e1 pilot infrastructure")
        self.commit = self.git("rev-parse", "HEAD")
        self.stubs.mkdir()
        executable(self.stubs / "serve-b0-stub.sh", B0_SERVE)
        executable(self.stubs / "serve-e1-stub.sh", E1_SERVE)
        (self.stubs / "probe_sidecar.py").write_text(PROBE_SIDECAR)

    def plan(self, kind: str) -> Path:
        return self.root / f"configs/e1-{kind}-plan.json"

    def mini_plan(self, name: str, runs: list[dict]) -> Path:
        plan = json.loads(self.plan("pilot").read_text())
        plan["runs"] = [{**r, "position": i} for i, r in enumerate(runs, start=1)]
        path = self.stubs / f"{name}.json"
        path.write_text(json.dumps(plan))
        return path

    def run(self, output: Path, plan: Path, **overrides) -> tuple[int, str]:
        env = self.h.env()
        for key in ("REPETITION", "EXPECTED_COMMIT"):
            env.pop(key, None)
        env.update(
            B0_REPO=str(self.h.repo),
            E1_REPO=str(self.repo),
            E1_PY=self.python,
            E1_PIN="0" * 40,
            PLAN=str(plan),
            EXPECTED_E1_COMMIT=self.commit,
            EXPECTED_B0_COMMIT=self.h.commit,
            E1_PILOT_B0_SERVE=str(self.stubs / "serve-b0-stub.sh"),
            E1_PILOT_E1_SERVE=str(self.stubs / "serve-e1-stub.sh"),
            STUB_SERVER=str(self.h.root / "tests/stub_pdd_server.py"),
            STUB_PROBE=str(self.stubs / "probe_sidecar.py"),
            B0_CAMPAIGN_COMMIT=self.h.commit,
        )
        env.pop("CAMPAIGN_ROOT", None)
        env.update({k: str(v) for k, v in overrides.items()})
        proc = subprocess.run(
            ["bash", str(self.root / "scripts/run-e1-pilot.sh"), str(output)],
            env=env,
            cwd=self.results.parent,
            capture_output=True,
            text=True,
            timeout=3600,
        )
        return proc.returncode, proc.stdout + proc.stderr


def summary_of(output: Path) -> dict:
    jobs = sorted((output / "jobs").iterdir())
    path = jobs[-1] / "analysis/summary.json"
    return json.loads(path.read_text()) if path.exists() else {}


def attempts(output: Path) -> list[Path]:
    return sorted(output.glob("runs/*/*/attempt-*"))


def validation(attempt: Path) -> dict:
    path = attempt / "validation.json"
    return json.loads(path.read_text()) if path.exists() else {}


# ---------------------------------------------------------------- scenarios


def test_plans(e1: E1Stub) -> None:
    sys.path.insert(0, str(e1.root / "scripts"))
    import e1_plan

    pilot = json.loads(e1.plan("pilot").read_text())
    blocks = [pilot["runs"][i : i + 3] for i in range(0, 12, 3)]
    check("pilot plan has 12 timed runs in 4 condition blocks of 3 arms",
          len(pilot["runs"]) == 12 and all(
              len({r["condition"] for r in b}) == 1
              and sorted(r["arm"] for r in b) == ["b0", "e1-off", "e1-on"]
              for b in blocks))  # fmt: skip
    off_first = sum(
        [r["arm"] for r in b].index("e1-off") < [r["arm"] for r in b].index("e1-on")
        for b in blocks
    )
    check("e1-off precedes e1-on in exactly half of the blocks", off_first == 2)
    check(
        "every arm takes every block position",
        all(
            {b[i]["arm"] for b in blocks} == {"b0", "e1-off", "e1-on"} for i in range(3)
        ),
    )
    check("pilot never loads the probe",
          not any(pilot["arms"][r["arm"]]["probe"] for r in pilot["runs"]))  # fmt: skip
    diag = json.loads(e1.plan("diagnostic").read_text())
    types = [r["type"] for r in diag["runs"]]
    check("diagnostic plan: 6 memory then 4 activation runs",
          types == ["memory"] * 6 + ["activation"] * 4)  # fmt: skip
    tampered = dict(pilot, chunk_size=2048)
    manifest = e1.h.root / "configs/official-conditions.json"
    check("verify rejects a changed chunk size",
          bool(e1_plan.verify(tampered, manifest)))  # fmt: skip
    probed = json.loads(json.dumps(pilot))
    probed["arms"]["e1-on"]["probe"] = True
    check("verify rejects a probed timed arm", bool(e1_plan.verify(probed, manifest)))


def test_pilot(e1: E1Stub) -> Path:
    before = fingerprint(e1.h.repo)
    out = e1.results / "e1-pilot-v1"
    rc, log = e1.run(out, e1.plan("pilot"))
    check("pilot job exits 0", rc == 0, log[-600:] if rc else "")
    s = summary_of(out)
    check("summary: 12/12 runs valid and complete",
          s.get("complete") and sum(r["execution_valid"] for r in s["runs"]) == 12,
          json.dumps([r["reasons"] for r in s.get("runs", []) if r["reasons"]])[:400])  # fmt: skip
    check("8 paired rows (4 conditions x 2 comparisons)", len(s.get("paired", [])) == 8)
    att = attempts(out)
    check("no probe directory in any timed run",
          not any((a / "probe").exists() for a in att))  # fmt: skip
    e1_runs = [a for a in att if a.parts[-3] != "b0"]
    b0_runs = [a for a in att if a.parts[-3] == "b0"]
    check("E1 arms record eager prefill, compiled decode and the research proxy",
          all(validation(a).get("launch", {}).get("prefill", [{}])[0].get("enforce_eager")
              is True
              and validation(a)["launch"]["decode"][0]["enforce_eager"] is False
              and validation(a)["launch"]["proxy"][0]["proxy"] == "research"
              for a in e1_runs) and len(e1_runs) == 8)  # fmt: skip
    check("e1-on runs use chunk 4096 and e1-off chunk 0",
          all(validation(a)["launch"]["prefill"][0]["chunk"]
              == (4096 if a.parts[-3] == "e1-on" else 0) for a in e1_runs))  # fmt: skip
    check("B0 anchor runs have no E1 launch record and run compiled",
          len(b0_runs) == 4 and all(
              "enforce_eager=False" in (a / "prefill.log").read_text() for a in b0_runs))  # fmt: skip
    check("git-commit.txt is the E1 commit for E1 arms and the B0 commit for b0",
          all((a / "git-commit.txt").read_text().strip()
              == (e1.h.commit if a.parts[-3] == "b0" else e1.commit) for a in att))  # fmt: skip
    check("startup KV memory parsed for every run",
          all(r["prefill_available_kv_cache_gib"] is not None for r in s["runs"]))  # fmt: skip
    check("every timed run has the benchmark-start log offsets and no compile line in the window",
          all((a / "log-offsets-at-benchmark-start.json").exists() for a in att)
          and all(r["prefill_compile_activity_in_window"] == 0
                  and r["decode_compile_activity_in_window"] == 0 for r in s["runs"]))  # fmt: skip
    check("startup logs: B0 compiled on both workers, E1 compiled decode and eager prefill",
          all(r["decode_compiled"] and r["decode_cudagraphs_captured"]
              and r["prefill_compiled"] == (r["arm"] == "b0") for r in s["runs"]))  # fmt: skip
    caches = sorted(p.name for p in (out / "vllm-cache").iterdir())
    first = {}
    for r in sorted(s["runs"], key=lambda r: r["position"]):
        first.setdefault(r["arm"], r)
    check("each arm has its own compile cache: cold on its first run, warm afterwards",
          caches == ["b0", "e1-off", "e1-on"]
          and all(r["decode_compile_cache"] == ("cold" if first[r["arm"]] is r else "warm")
                  for r in s["runs"]))  # fmt: skip
    check("timed runs: no DEBUG logging, no CUDA-graph metrics, no probe",
          all(not validation(a)["execution_evidence"][role]["debug_logging"]
              and validation(a)["execution_evidence"][role]["cudagraph_runtime_in_window"] is None
              for a in att for role in ("prefill", "decode"))
          and all(validation(a)["launch"]["decode"][0]["cudagraph_metrics"] == "0"
                  for a in e1_runs))  # fmt: skip
    check("activation memory is n/a (never zero) in timed runs",
          all(r["prefill_torch_peak_increase_gib"] is None for r in s["runs"]))  # fmt: skip
    check("both B0 commits are recorded in the job and every attempt",
          all(json.loads((a / "attempt.json").read_text())["b0_campaign_commit"] == e1.h.commit
              and "benchmark_paths_identical=true" in (a / "b0-benchmark-equivalence.txt").read_text()
              for a in att))  # fmt: skip
    arrival = [r["arrival_error_p99_s"] for r in s["runs"]]
    check(
        "arrival error is computed for every timed run",
        all(v is not None for v in arrival),
    )
    p0 = s["paired"][0] if s.get("paired") else {}
    check("paired rows carry absolute and percentage differences, including completion, NIXL and dispatch",
          all(f"{k}_{x}" in p0 for k in ("ttft_p95_ms", "tpot_p95_ms", "completion_rate",
                                         "prefill_nixl_failed", "decode_nixl_failed",
                                         "arrival_error_p99_s", "dispatch_lag_p99_s")
              for x in ("diff", "pct")))  # fmt: skip
    report_md = (
        sorted((out / "jobs").iterdir())[-1] / "analysis/report.md"
    ).read_text()
    check("report shows primary and secondary paired tables and the activation-memory note",
          "primary metrics (single runs)" in report_md
          and "secondary and execution metrics" in report_md
          and "n/a by design" in report_md and "no\nsignificance" in report_md)  # fmt: skip
    check("pilot leaves the B0 checkout unchanged", fingerprint(e1.h.repo) == before)
    check("report states descriptive single runs",
          "descriptive only" in (sorted((out / "jobs").iterdir())[-1]
                                 / "analysis/report.md").read_text())  # fmt: skip
    rc, log = e1.run(out, e1.plan("pilot"), PBS_JOBID="resubmit.stub")
    rows = (out / "jobs/resubmit.stub/runs.tsv").read_text().splitlines()[1:]
    check("resubmission skips every valid run",
          rc == 0 and len(rows) == 12 and all("skipped-existing-valid" in r for r in rows),
          log[-300:] if rc else "")  # fmt: skip
    return out


def test_diagnostic(e1: E1Stub) -> None:
    out = e1.results / "e1-diagnostic-v1"
    rc, log = e1.run(out, e1.plan("diagnostic"))
    check("diagnostic job exits 0", rc == 0, log[-600:] if rc else "")
    s = summary_of(out)
    check("diagnostic: 10/10 runs valid", s.get("complete") is True,
          json.dumps([r["reasons"] for r in s.get("runs", []) if r["reasons"]])[:400])  # fmt: skip
    mem = s.get("memory", {})
    check("memory profile for b0, e1-off and e1-on, two repeats each",
          sorted(mem) == ["b0", "e1-off", "e1-on"]
          and all(len(v["prefill_torch_peak_increase_gib"]) == 2 for v in mem.values()))  # fmt: skip
    check("memory values are parsed, not defaulted",
          mem.get("e1-on", {}).get("prefill_torch_peak_increase_gib") == [1.02, 1.02]
          and mem.get("e1-off", {}).get("prefill_torch_peak_increase_gib") == [1.29, 1.29])  # fmt: skip
    act = [r for r in s.get("runs", []) if r["type"] == "activation"]
    check("activation runs report chunked forwards and the peak-increase band",
          len(act) == 4 and all(
              r["activation_prefill_forwards"] and r["activation_forwards_chunked"]
              and r["activation_forwards_in_peak_increase_band"] for r in act))  # fmt: skip
    frac = [r["activation_forwards_chunked_fraction"] for r in act]
    check("chunked fraction matches the synthetic 2-in-3 pattern",
          all(f is not None and 0.55 < f < 0.8 for f in frac), str(frac))  # fmt: skip
    tokens = [r["activation_tokens_chunked_fraction"] for r in act]
    check("chunked token fraction matches the pattern (12492 of 12592 rows)",
          all(t is not None and 0.98 < t < 1.0 for t in tokens), str(tokens))  # fmt: skip
    check("remainders: 4300 rows leave 204, 8192 rows are an exact multiple; 2 chunks each",
          all(json.loads(r["activation_remainder_bands"])["1-512"] > 0
              and json.loads(r["activation_remainder_bands"])["4096 (exact multiple)"] > 0
              and set(json.loads(r["activation_chunks_per_chunked_forward"])) == {"2"}
              and r["activation_rows_per_forward_max"] == 8192 for r in act))  # fmt: skip
    check("activation runs log CUDA-graph runtime: decode replays graphs, eager prefill none",
          all(r["decode_cudagraph_replay_fraction"] == 1.0
              and r["prefill_cudagraph_replay_fraction"] == 0.0 for r in act))  # fmt: skip


def expect_invalid(e1: E1Stub, name: str, runs: list[dict], needle: str, **env) -> None:
    out = e1.results / name / "e1-pilot-v1"
    rc, log = e1.run(out, e1.mini_plan(name, runs), **env)
    att = attempts(out)
    reasons = [x for a in att for x in validation(a).get("reasons", [])]
    check(f"{name}: run is invalid ({needle})",
          rc != 0 and att and any(needle in x for x in reasons), str(reasons)[:300])  # fmt: skip


def insert_log(attempt: Path, role: str, line: str, before_window: bool) -> None:
    """Insert a log line before or inside the timed window, shifting offsets."""
    log = attempt / f"{role}.log"
    data = log.read_bytes()
    names = ("log-offsets-at-benchmark-start.json", "log-offsets-at-shutdown.json")
    offsets = [json.loads((attempt / n).read_text()) for n in names]
    at = offsets[0][f"{role}.log"] if not before_window else 0
    if not before_window:  # just after the window starts
        at = data.index(b"\n", at) + 1 if b"\n" in data[at:] else at
    log.write_bytes(data[:at] + line.encode() + data[at:])
    for i, n in enumerate(names):
        if before_window or i == 1:
            offsets[i][f"{role}.log"] += len(line.encode())
        (attempt / n).write_text(json.dumps(offsets[i]))


def offline_validate(e1: E1Stub, pilot_out: Path, name: str, role: str, line: str,
                     before_window: bool) -> dict:  # fmt: skip
    src = next(a for a in attempts(pilot_out) if a.parts[-3] == "e1-off")
    dst = e1.results / f"offline-{name}" / "e1-pilot-v1" / src.relative_to(pilot_out)
    shutil.copytree(src, dst)
    (dst / "validation.json").unlink()
    insert_log(dst, role, line, before_window)
    proc = subprocess.run(
        [e1.python, str(e1.root / "analysis/analyze_e1_pilot.py"),
         "--b0-root", str(e1.h.root), "--plan", str(e1.plan("pilot")),
         "--validate-attempt", str(dst)],
        capture_output=True, text=True,
    )  # fmt: skip
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_offline(e1: E1Stub, pilot_out: Path) -> None:
    r = offline_validate(e1, pilot_out, "late-compile", "decode",
                         "INFO Compiling a graph for compile range (1, 8) takes 1.00 s\n", False)  # fmt: skip
    check("compilation inside the timed window is flagged (run stays valid)",
          r["execution_valid"] and "compilation_during_benchmark:decode" in r["flags"], str(r))  # fmt: skip
    r = offline_validate(e1, pilot_out, "debug", "prefill",
                         "(EngineCore pid=1) DEBUG 12-29 10:00:00 [x.py:1] detail\n", True)  # fmt: skip
    check("DEBUG logging in a timed run makes it invalid",
          not r["execution_valid"] and any("DEBUG" in x for x in r["reasons"]), str(r))  # fmt: skip
    r = offline_validate(e1, pilot_out, "metrics", "decode",
                         "| 3 | 4 | 1 | FULL | 50 |\n", False)  # fmt: skip
    check("CUDA-graph metrics in a timed run make it invalid",
          not r["execution_valid"] and any("CUDA-graph metrics" in x for x in r["reasons"]), str(r))  # fmt: skip


def test_faults(e1: E1Stub) -> None:
    on = [{"type": "benchmark", "arm": "e1-on", "condition": "wl1-x1"}]
    expect_invalid(e1, "forced_probe", on, "prefill launch probe", STUB_FORCE_PROBE=1)
    expect_invalid(e1, "decode_eager", on, "decode launch enforce_eager",
                   STUB_DECODE_EAGER=1)  # fmt: skip
    expect_invalid(
        e1, "wrong_chunk", on, "prefill launch chunk", STUB_CHUNK_OVERRIDE=2048
    )
    expect_invalid(e1, "toy_proxy", on, "proxy launch proxy", STUB_PROXY_KIND="toy")
    off = [{"type": "benchmark", "arm": "e1-off", "condition": "wl2-x2"}]
    expect_invalid(e1, "short_keepalive", off, "keepalive", STUB_PROXY_KEEPALIVE=4.0)
    expect_invalid(e1, "decode_not_compiled", off, "decode log shows no compilation",
                   STUB_DECODE_NO_COMPILE=1)  # fmt: skip
    expect_invalid(e1, "prefill_compiled", on, "eager prefill logged compilation",
                   STUB_PREFILL_COMPILED=1)  # fmt: skip
    rc, log = e1.run(e1.results / "debug-env" / "e1-pilot-v1", e1.plan("pilot"),
                     VLLM_LOGGING_LEVEL="DEBUG")  # fmt: skip
    check(
        "refuses VLLM_LOGGING_LEVEL=DEBUG for the job",
        rc != 0 and "VLLM_LOGGING_LEVEL" in log,
    )
    rc, log = e1.run(e1.results / "metrics-env" / "e1-pilot-v1", e1.plan("pilot"),
                     E1_CUDAGRAPH_METRICS=1)  # fmt: skip
    check(
        "refuses a preset E1_CUDAGRAPH_METRICS",
        rc != 0 and "E1_CUDAGRAPH_METRICS" in log,
    )

    official = e1.results / "official-root"
    (official / "e1-pilot-v1").mkdir(parents=True)
    rc, log = e1.run(official / "e1-pilot-v1", e1.plan("pilot"), CAMPAIGN_ROOT=official)
    check("refuses an output root inside CAMPAIGN_ROOT",
          rc != 0 and "inside CAMPAIGN_ROOT" in log
          and not any((official / "e1-pilot-v1").iterdir()))  # fmt: skip
    rc, log = e1.run(e1.results / "wrong-name", e1.plan("pilot"))
    check("refuses an output root not named after the plan",
          rc != 0 and "must be named" in log and not (e1.results / "wrong-name").exists())  # fmt: skip
    script = e1.root / "scripts/e1_plan.py"
    script.write_text(script.read_text() + "\n# local edit\n")
    rc, log = e1.run(e1.results / "dirty" / "e1-pilot-v1", e1.plan("pilot"))
    check("refuses a dirty E1 checkout", rc != 0 and "differ from HEAD" in log)
    e1.git("checkout", "--", ".")
    rc, log = e1.run(e1.results / "wrong" / "e1-pilot-v1", e1.plan("pilot"),
                     EXPECTED_B0_COMMIT="f" * 40)  # fmt: skip
    check("refuses an unexpected B0 commit", rc != 0 and "B0 HEAD" in log)
    rc, log = e1.run(e1.results / "not-ancestor" / "e1-pilot-v1", e1.plan("pilot"),
                     B0_CAMPAIGN_COMMIT=e1.commit)  # fmt: skip
    check("refuses a campaign commit that is not an ancestor of the B0 HEAD",
          rc != 0 and "not an ancestor" in log)  # fmt: skip
    # Last: a later B0 commit that changes a benchmark path.
    official = e1.h.root / "scripts/run-b0-official.sh"
    official.write_text(official.read_text() + "\n# later change\n")
    e1.h.git("commit", "-qam", "change a benchmark path")
    head = e1.h.git("rev-parse", "HEAD")
    rc, log = e1.run(e1.results / "not-equivalent" / "e1-pilot-v1", e1.plan("pilot"),
                     EXPECTED_B0_COMMIT=head)  # fmt: skip
    check("refuses a B0 checkout whose benchmark paths differ from the campaign commit",
          rc != 0 and "differ from the campaign commit" in log
          and "run-b0-official.sh" in log)  # fmt: skip
    e1.h.git("reset", "-q", "--hard", e1.h.commit)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b0-repo", type=Path, required=True)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument(
        "--python", default=os.environ.get("WORKLOAD_PYTHON", sys.executable)
    )
    args = parser.parse_args()
    b0h = load_b0_harness(args.b0_repo)
    if not b0h.ports_free():
        raise SystemExit("Ports 8100/8200/8192 must be free")
    args.workdir.mkdir()
    work = args.workdir.resolve()
    h = b0h.Harness(work / "b0", args.python)
    (work / "b0").mkdir()
    h.setup()
    r = h.freeze()
    if r.returncode:
        raise SystemExit(r.stderr)
    h.git("add", "-A")
    h.git("commit", "-qm", "freeze official conditions")
    h.commit = h.git("rev-parse", "HEAD")
    e1 = E1Stub(work, args.python, h)
    e1.setup()
    e1.results.mkdir()
    test_plans(e1)
    pilot_out = test_pilot(e1)
    test_diagnostic(e1)
    test_offline(e1, pilot_out)
    test_faults(e1)
    check("no stub server survives", b0h.ports_free())
    failed = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    for n in failed:
        print(f"  FAILED: {n}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
