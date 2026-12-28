#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end regression tests for the official B0 benchmark infrastructure.

Runs the real freeze script, runner (run-b0-official.sh) and analyzer against
CPU stub servers (stub_pdd_server.py) in a throw-away git repository with
small synthetic datasets. Needs bash, git, curl, perl and the workload Python
(aiohttp, numpy, regex). Ports 8100, 8200 and 8192 must be free.

Usage: run_official_regression.py --workdir NEW_DIR [--quick]
"""

import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import socket
import stat
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
FILES = (
    "scripts/run-b0-official.sh",
    "scripts/b0-common.sh",
    "analysis/analyze_official.py",
    "analysis/analyze_bottlenecks.py",
    "analysis/error_classification.py",
    "analysis/analyze_results.py",
    "analysis/retrospective_official.py",
    "analysis/tpot_investigation.py",
    "analysis/b0_figures.py",
    "workloads/request_arrivals.py",
    "workloads/benchmark_pdd.py",
    "workloads/freeze_official_conditions.py",
    "configs/official.env.example",
    "proxy/research_proxy.py",
    "tests/stub_pdd_server.py",
)
CAMPAIGN = "b0-official-seed0-v2"
BASELINE = "b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0"
FACTORS = (0.25, 0.5, 1, 2, 3, 4)
REFERENCE = {"wl1": 40.0, "wl2": 8.0}

STUBS = {
    "uname": "echo Linux\n",
    "setsid": "exec perl -e 'setpgrp(0, 0); exec @ARGV or die $!' -- \"$@\"\n",
    "timeout": 'shift 2\nexec "$@"\n',
    "sha256sum": 'exec shasum -a 256 "$@"\n',
    "uv": "echo 'stub-package==0'\n",
    "date": (
        "if [[ ${1:-} == --iso-8601=seconds ]]; then\n"
        "    exec /bin/date +%Y-%m-%dT%H:%M:%S%z\n"
        "fi\n"
        'exec /bin/date "$@"\n'
    ),
    "nvidia-smi": r"""
case "$*" in
  *query-compute-apps*)
    [[ -e $STUB_GPU_BUSY ]] && echo "GPU-stub-prefill, 4242, python, 2000 MiB"
    exit 0 ;;
  *"uuid,memory.used --format=csv,noheader,nounits"*)
    printf 'GPU-stub-prefill, 0\nGPU-stub-decode, 0\n' ;;
  *-lms*)
    echo 'timestamp, uuid, memory.used [MiB], utilization.gpu [%]'
    while :; do
      echo "2026/01/01 00:00:00.000, GPU-stub-prefill, 30000 MiB, 50 %"
      echo "2026/01/01 00:00:00.000, GPU-stub-decode, 31000 MiB, 20 %"
      sleep 0.2
    done ;;
  *) echo "stub nvidia-smi $*" ;;
esac
""",
}

SERVE = """#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "$1" in
  prefill) port=8100 ;; decode) port=8200 ;; proxy) port=8192 ;;
  *) exit 2 ;;
esac
exec "$STUB_PYTHON" -u tests/stub_pdd_server.py "$1" "$port"
"""

RESULTS = []


def check(name, condition, detail=""):
    RESULTS.append((name, bool(condition)))
    print(
        f"{'PASS' if condition else 'FAIL'}: {name}"
        + (f" ({detail})" if detail else "")
    )
    return condition


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def executable(path, text):
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


class Harness:
    def __init__(self, work, python):
        self.work = work
        self.python = python
        self.repo = work / "repo"
        self.root = self.repo / "research" / "prefill_pd"
        self.bin = work / "bin"
        self.busy = work / "gpu-busy"

    # ----------------------------------------------------------------- setup
    def git(self, *args, check=True):
        return subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=check,
            capture_output=True,
            text=True,
        ).stdout.strip()

    def setup(self):
        for rel in FILES:
            dst = self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(SRC / rel, dst)
        executable(self.root / "scripts/serve-b0.sh", SERVE)
        (self.root / "README.md").write_text("stub campaign repository\n")

        gen = self.root / "workloads/generated"
        gen.mkdir()
        (gen / ".gitignore").write_text("*\n!.gitignore\n")
        wl1 = [
            {"id": f"user{u}", "conversations": [{"value": f"user {u} question {i}"}]}
            for u in range(4)
            for i in range(5)
        ]
        wl2 = [
            {"id": f"doc{u}", "conversations": [{"value": f"long document {u} " * 20}]}
            for u in range(6)
        ]
        lines = []
        for name, data in (("wl1", wl1), ("wl2", wl2)):
            path = gen / f"{name}.json"
            path.write_text(json.dumps(data))
            lines.append(f"{sha(path)}  generated/{name}.json\n")
        (self.root / "workloads/dataset_checksums.sha256").write_text("".join(lines))

        summary = {
            "complete": True,
            "seed": 0,
            "expected_output_len": 16,
            "workloads": {},
        }
        for w, ref in REFERENCE.items():
            summary["workloads"][w] = {
                "reference_qps": ref,
                "throughput_req_s": ref,
                "benchmark_qps": {f"{f:g}x": ref * f for f in FACTORS},
            }
        self.summary = self.work / "saturation-summary.json"
        self.summary.write_text(json.dumps(summary, indent=2))

        self.bin.mkdir()
        for name, body in STUBS.items():
            executable(self.bin / name, "#!/usr/bin/env bash\n" + body)
        venv = self.repo / ".venv/bin"
        venv.mkdir(parents=True)
        executable(venv / "python", "#!/usr/bin/env bash\necho 0.0.0+stub\n")
        (self.repo / ".gitignore").write_text(".venv/\n")

        subprocess.run(["git", "init", "-q", str(self.repo)], check=True)
        self.git("config", "user.email", "stub@example.invalid")
        self.git("config", "user.name", "stub")
        self.git("add", "-A")
        self.git("commit", "-qm", "infrastructure")
        self.infra_commit = self.git("rev-parse", "HEAD")

    def freeze(self, *extra):
        return subprocess.run(
            [
                self.python,
                str(self.root / "workloads/freeze_official_conditions.py"),
                "--saturation-summary",
                str(self.summary),
                *extra,
            ],
            capture_output=True,
            text=True,
            cwd=self.work,
        )

    def env(self, **overrides):
        env = dict(os.environ)
        env.update(
            PATH=f"{self.bin}:{env['PATH']}",
            STUB_PYTHON=self.python,
            STUB_GPU_BUSY=str(self.busy),
            WORKLOAD_PYTHON=self.python,
            MODEL="/stub/model",
            BASELINE_COMMIT=BASELINE,
            DTYPE="bfloat16",
            MAX_MODEL_LEN="65536",
            MAX_BATCHED_TOKENS="8192",
            MAX_NUM_SEQS="64",
            PREFILL_MAX_NUM_SEQS="64",
            DECODE_MAX_NUM_SEQS="64",
            GPU_MEMORY_UTILIZATION="0.90",
            OUTPUT_LEN="16",
            PREFILL_GPU="GPU-stub-prefill",
            DECODE_GPU="GPU-stub-decode",
            SERVER_STARTUP_TIMEOUT="30",
            SERVER_POLL_INTERVAL="0.2",
            GPU_IDLE_TIMEOUT="3",
            BENCHMARK_TIMEOUT="120",
            GPU_SAMPLE_INTERVAL_MS="200",
            PREFILL_PORT="8100",
            DECODE_PORT="8200",
            PROXY_PORT="8192",
            VLLM_LOGGING_LEVEL="INFO",
            REPETITION="rep1",
            EXPECTED_COMMIT=self.commit,
        )
        for key in (
            "RUNS",
            "PBS_JOBID",
            "STUB_FAIL_EVERY",
            "STUB_PREFILL_EXIT_FOR",
            "STUB_PROXY_EXIT_AFTER",
            "STUB_EAGER",
            "STUB_PROXY_TRANSPORT_EVERY",
            "STUB_KV_EXPIRED",
            "STUB_NIXL_FAILED",
            "STUB_PROXY_KEEPALIVE",
            "VLLM_HTTP_TIMEOUT_KEEP_ALIVE",
        ):
            env.pop(key, None)
        env.update({k: str(v) for k, v in overrides.items()})
        return env

    def run(self, campaign, wait=True, **overrides):
        Path(campaign).parent.mkdir(parents=True, exist_ok=True)
        cmd = ["bash", str(self.root / "scripts/run-b0-official.sh"), str(campaign)]
        proc = subprocess.Popen(
            cmd,
            env=self.env(**overrides),
            cwd=self.work,
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if not wait:
            return proc
        out, _ = proc.communicate(timeout=1800)
        return proc.returncode, out

    def analyze(self, *args):
        return subprocess.run(
            [
                self.python,
                str(self.root / "analysis/analyze_official.py"),
                "--root",
                str(self.root),
                "--manifest",
                str(self.root / "configs/official-conditions.json"),
                *args,
            ],
            capture_output=True,
            text=True,
        )

    def manifest(self):
        return json.loads((self.root / "configs/official-conditions.json").read_text())


def ports_free():
    for port in (8100, 8200, 8192):
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return False
    return True


def attempts(campaign, run_id):
    d = campaign / "runs" / run_id
    return sorted(p.name for p in d.iterdir()) if d.exists() else []


def runs_tsv(campaign):
    rows = []
    for job in sorted((campaign / "jobs").iterdir()):
        lines = (job / "runs.tsv").read_text().splitlines()[1:]
        rows.append([line.split("\t") for line in lines])
    return rows


# ---------------------------------------------------------------- scenarios


def test_freeze(h):
    r = h.freeze()
    check("freeze writes manifest and 12 traces", r.returncode == 0, r.stderr[-300:])
    m = h.manifest()
    check("manifest has 12 conditions", len(m["conditions"]) == 12)
    check(
        "offered QPS is reference * factor, unrounded",
        all(
            c["offered_qps"] == REFERENCE[c["workload"]] * c["load_factor"]
            for c in m["conditions"]
        ),
    )
    orders = [m["run_order"][r]["conditions"] for r in m["repetitions"]]
    check(
        "each repetition order is a permutation of all 12 conditions",
        all(sorted(o) == sorted(c["id"] for c in m["conditions"]) for o in orders),
    )
    check(
        "repetition orders differ (independently shuffled)",
        len({tuple(o) for o in orders}) == 3,
    )
    sums = (h.root / "workloads/official-traces/SHA256SUMS").read_text()
    check(
        "SHA256SUMS matches the trace files",
        all(
            sha(h.root / "workloads/official-traces" / line.split()[1])
            == line.split()[0]
            for line in sums.splitlines()
        ),
    )
    check(
        "manifest stores no campaign commit hash", h.infra_commit not in json.dumps(m)
    )
    r = h.freeze()
    check(
        "second freeze refuses to overwrite",
        r.returncode != 0 and "Refusing to overwrite" in r.stderr,
    )
    r = h.freeze("--verify")
    check(
        "freeze --verify reproduces byte for byte",
        r.returncode == 0 and "VERIFY OK" in r.stdout,
    )

    check(
        "manifest is the v2 campaign with proxy and launcher provenance",
        m["campaign"] == CAMPAIGN
        and {"proxy/research_proxy.py", "scripts/serve-b0.sh"} <= set(m["code_sha256"])
        and m["b0_config"]["proxy_keepalive_expiry_s"] == 2.0,
    )
    manifest = h.root / "configs/official-conditions.json"
    frozen = manifest.read_bytes()
    manifest.unlink()
    r = h.freeze()
    check(
        "refreeze keeps byte-identical traces and reproduces the manifest",
        r.returncode == 0
        and "Kept 13 existing" in r.stdout
        and manifest.read_bytes() == frozen,
        r.stderr[-200:],
    )
    trace = h.root / m["conditions"][5]["trace"]
    original = trace.read_bytes()
    trace.write_bytes(original + b" ")
    manifest.unlink()
    r = h.freeze()
    check(
        "refreeze refuses a trace that differs",
        r.returncode != 0
        and "Refusing to overwrite" in r.stderr
        and not manifest.exists(),
    )
    trace.write_bytes(original)
    manifest.write_bytes(frozen)

    h.git("add", "-A")
    h.git("commit", "-qm", "freeze official conditions")
    h.commit = h.git("rev-parse", "HEAD")

    trace = h.root / m["conditions"][0]["trace"]
    original = trace.read_bytes()
    trace.write_bytes(original.replace(b"0.0", b"0.5", 1))
    r = h.freeze("--verify")
    check(
        "freeze --verify detects a tampered trace",
        r.returncode == 1 and "VERIFY FAILED" in r.stdout,
    )
    trace.write_bytes(original)


def test_commit_and_preflight(h, work):
    m = h.manifest()
    camp = work / "c-guard" / CAMPAIGN
    rc, out = h.run(camp, EXPECTED_COMMIT=h.infra_commit)
    check("wrong EXPECTED_COMMIT is refused", rc != 0 and "!= EXPECTED_COMMIT" in out)
    rc, out = h.run(camp, EXPECTED_COMMIT="abc123")
    check("abbreviated EXPECTED_COMMIT is refused", rc != 0 and "40-character" in out)

    readme = h.root / "README.md"
    readme.write_text(readme.read_text() + "dirty\n")
    rc, out = h.run(camp)
    check("dirty tracked tree is refused", rc != 0 and "differ from HEAD" in out)
    h.git("checkout", "--", ".")

    rc, out = h.run(camp, GPU_MEMORY_UTILIZATION="0.85")
    check(
        "non-frozen B0 config is refused",
        rc != 0 and "Frozen B0 configuration mismatch" in out,
    )
    rc, out = h.run(camp, RUNS="wl3-x1")
    check("unknown condition ID is refused", rc != 0 and "unknown condition" in out)
    rc, out = h.run(camp, REPETITION="rep9")
    check("unknown repetition is refused", rc != 0 and "rep9" in out)

    # A tampered trace committed at the expected commit still fails preflight.
    trace = h.root / m["conditions"][3]["trace"]
    original = trace.read_bytes()
    trace.write_bytes(original.replace(b"0.0", b"0.25", 1))
    h.git("commit", "-qam", "tamper")
    rc, out = h.run(camp, EXPECTED_COMMIT=h.git("rev-parse", "HEAD"))
    check(
        "committed tampered trace fails preflight",
        rc != 0 and "checksum mismatch" in out,
    )
    client = h.root / "workloads/benchmark_pdd.py"
    h.git("reset", "-q", "--hard", h.commit)
    client.write_text(client.read_text() + "\n")
    h.git("commit", "-qam", "client drift")
    rc, out = h.run(camp, EXPECTED_COMMIT=h.git("rev-parse", "HEAD"))
    check("modified benchmark client fails preflight", rc != 0 and "drift" in out)
    h.git("reset", "-q", "--hard", h.commit)
    check("guard failures create no campaign directory", not camp.exists())


def test_full_campaign(h, work, quick):
    m = h.manifest()
    camp = work / "c-full" / CAMPAIGN
    reps = m["repetitions"]
    runs = {}
    if quick:
        runs = {"RUNS": " ".join(m["run_order"]["rep1"]["conditions"][:3])}
    for i, rep in enumerate(reps):
        rc, out = h.run(camp, REPETITION=rep, PBS_JOBID=f"job{i + 1}.stub", **runs)
        check(f"{rep} job exits 0", rc == 0, out[-400:] if rc else "")
    check("ports free after jobs", ports_free())

    expected = [
        f"{cid}-seed0-{rep}"
        for rep in reps
        for cid in m["run_order"][rep]["conditions"]
        if not quick or cid in runs["RUNS"].split()
    ]
    rows = runs_tsv(camp)
    executed = [r[0] for job in rows for r in job]
    check("runs executed in the frozen per-repetition order", executed == expected)
    check(
        "every run has exactly one attempt",
        all(
            attempts(camp, rid) == [f"attempt-01-job{reps.index(rid[-4:]) + 1}.stub"]
            for rid in expected
        ),
    )
    trace_ok = all(
        sha(camp / "runs" / rid / attempts(camp, rid)[0] / "arrivals.json")
        == m["conditions"][
            [c["id"] for c in m["conditions"]].index(rid.rsplit("-seed", 1)[0])
        ]["trace_sha256"]
        for rid in expected
    )
    check("every attempt used its frozen trace byte for byte", trace_ok)

    r = h.analyze(
        "--expected-commit",
        h.commit,
        "--campaign-root",
        str(camp),
        "--output",
        str(work / "full-summary.json"),
        *(["--allow-incomplete"] if quick else []),
    )
    s = json.loads((work / "full-summary.json").read_text())
    if quick:
        check(
            "quick campaign is reported incomplete",
            not s["complete"] and s["runs_selected"] == 9,
        )
    else:
        check(
            "36/36 runs selected and campaign complete",
            r.returncode == 0 and s["complete"] and s["runs_selected"] == 36,
        )
        check(
            "all 12 conditions aggregate over 3 repetitions",
            all(
                c["complete"] and c["achieved_throughput_req_s"]["n"] == 3
                for c in s["conditions"]
            ),
        )
    check(
        "all requests succeeded is reported", s["all_requests_succeeded"] is (not quick)
    )
    sel = [run["selected"] for run in s["runs"] if run["selected"]]
    fcs = [x["failure_classification"] for x in sel]
    check(
        "clean runs carry no failure classes or flags", all(not x["flags"] for x in sel)
    )
    check(
        "log windows recorded at shutdown for every role",
        all(set(f["log_window"].values()) == {"recorded"} for f in fcs),
    )
    check(
        "noisy server shutdown is not counted as a runtime error",
        all(set(f["runtime_log_errors"].values()) == {0} for f in fcs)
        and all(min(f["shutdown_log_errors"].values()) > 0 for f in fcs),
    )
    check(
        "every attempt confirms the research proxy keep-alive",
        all(
            "PD_PROXY_CONFIG"
            in (camp / "runs" / x["run_id"] / x["attempt"] / "proxy.log").read_text()
            for x in sel
        ),
    )
    check(
        "offered, trace-realized, dispatch and achieved rates all reported",
        all(
            x["offered_qps"]
            and x["trace_realized_qps"]
            and x["dispatch_qps"]
            and x["achieved_throughput_req_s"]
            for x in sel
        ),
    )
    check(
        "KV capacity parsed from cache_config_info",
        all(
            x["workers"]["prefill"]["kv_capacity"]["kv_tokens"] == 9838 * 16
            for x in sel
        ),
    )
    check("runs CSV written", (work / "full-summary-runs.csv").exists())
    r = h.analyze(
        "--expected-commit",
        h.commit,
        "--campaign-root",
        str(camp),
        "--output",
        str(work / "full-summary.json"),
        "--allow-incomplete",
    )
    check(
        "campaign report never overwrites",
        r.returncode != 0 and "FileExists" in r.stderr,
    )
    r = h.analyze(
        "--expected-commit",
        h.infra_commit,
        "--campaign-root",
        str(camp),
        "--output",
        str(work / "wrong-commit.json"),
        "--allow-incomplete",
    )
    s = json.loads((work / "wrong-commit.json").read_text())
    check(
        "report against a different commit selects nothing",
        s["runs_selected"] == 0 and r.returncode == 0,
    )
    return camp


def test_recovery(h, work):
    camp = work / "c-recovery" / CAMPAIGN
    runs = "wl1-x1 wl2-x2"
    rc, out = h.run(
        camp, RUNS=runs, STUB_PREFILL_EXIT_FOR="wl1-x1", PBS_JOBID="r1.stub"
    )
    rid = "wl1-x1-seed0-rep1"
    a1 = camp / "runs" / rid / "attempt-01-r1.stub"
    v = json.loads((a1 / "validation.json").read_text())
    check("crashed server makes the job exit non-zero", rc != 0)
    check(
        "crash error is counted in the runtime log window",
        v["failure_classification"]["runtime_log_errors"]["prefill"] >= 1,
    )
    check(
        "crashed attempt is execution-invalid and marked INCOMPLETE",
        not v["execution_valid"] and (a1 / "INCOMPLETE").exists(),
        "; ".join(v["reasons"]),
    )
    check(
        "other run in the same job is still valid",
        json.loads(
            (
                camp / "runs/wl2-x2-seed0-rep1/attempt-01-r1.stub/validation.json"
            ).read_text()
        )["execution_valid"],
    )
    check("ports free after crash cleanup", ports_free())

    rc, out = h.run(camp, RUNS=runs, PBS_JOBID="r2.stub")
    rows = runs_tsv(camp)[1]
    check("rerun exits 0", rc == 0, out[-400:] if rc else "")
    check(
        "rerun skips the run with a valid attempt",
        ["wl2-x2-seed0-rep1", "attempt-01-r1.stub", "skipped-existing-valid", "-"]
        in rows,
    )
    check(
        "rerun adds attempt-02 and preserves attempt-01",
        attempts(camp, rid) == ["attempt-01-r1.stub", "attempt-02-r2.stub"],
    )

    # A later, artificially better attempt must not displace the first valid one.
    a2 = camp / "runs" / rid / "attempt-02-r2.stub"
    a3 = camp / "runs" / rid / "attempt-03-manual"
    shutil.copytree(a2, a3)
    (a3 / "validation.json").unlink()
    (a3 / "attempt.json").write_text(
        json.dumps(
            {
                **json.loads((a2 / "attempt.json").read_text()),
                "attempt": a3.name,
                "job_id": "manual",
            }
        )
    )
    res = json.loads((a3 / "result.json").read_text())
    res["duration"] /= 10
    (a3 / "result.json").write_text(json.dumps(res))
    r = h.analyze(
        "--expected-commit",
        h.commit,
        "--campaign-root",
        str(camp),
        "--output",
        str(work / "recovery.json"),
        "--allow-incomplete",
    )
    run = next(
        x
        for x in json.loads((work / "recovery.json").read_text())["runs"]
        if x["run_id"] == rid
    )
    statuses = [a["status"] for a in run["attempts"]]
    check(
        "first valid attempt selected, not the best",
        run["selected_attempt"] == "attempt-02-r2.stub"
        and statuses == ["execution-invalid", "selected", "valid-not-selected"],
        statuses,
    )
    r = h.analyze(
        "--expected-commit",
        h.commit,
        "--campaign-root",
        str(camp),
        "--output",
        str(work / "recovery-strict.json"),
    )
    check(
        "incomplete campaign report exits 1 without --allow-incomplete",
        r.returncode == 1,
    )


def test_sigterm(h, work):
    camp = work / "c-sigterm" / CAMPAIGN
    order = h.manifest()["run_order"]["rep1"]["conditions"]
    first, later = sorted(("wl2-x0.25", "wl2-x0.5"), key=order.index)
    proc = h.run(camp, wait=False, RUNS=f"{first} {later}", PBS_JOBID="t1.stub")
    rid = f"{first}-seed0-rep1"
    cmd_file = camp / "runs" / rid / "attempt-01-t1.stub" / "benchmark-command.sh"
    deadline = time.time() + 60
    while not cmd_file.exists() and time.time() < deadline:
        time.sleep(0.2)
    time.sleep(0.3)
    os.kill(proc.pid, signal.SIGTERM)
    out, _ = proc.communicate(timeout=120)
    a1 = cmd_file.parent
    check("SIGTERM stops the job with exit 143", proc.returncode == 143, out[-300:])
    check(
        "interrupted attempt marked INCOMPLETE without FINISHED",
        (a1 / "INCOMPLETE").exists() and not (a1 / "FINISHED").exists(),
    )
    check(
        "job records the interruption", (camp / "jobs/t1.stub/interrupted.txt").exists()
    )
    time.sleep(1)
    check("no stub server survives SIGTERM", ports_free())
    check("later run was not started", not (camp / f"runs/{later}-seed0-rep1").exists())
    rc, out = h.run(camp, RUNS=f"{first} {later}", PBS_JOBID="t2.stub")
    check("resubmission completes both runs", rc == 0, out[-300:] if rc else "")
    check(
        "interrupted attempt preserved beside the new one",
        attempts(camp, rid) == ["attempt-01-t1.stub", "attempt-02-t2.stub"],
    )


def test_request_failures(h, work):
    camp = work / "c-failures" / CAMPAIGN
    rid = "wl1-x2-seed0-rep1"
    rc, out = h.run(camp, RUNS="wl1-x2", STUB_FAIL_EVERY=3, PBS_JOBID="f1.stub")
    v = json.loads(
        (camp / "runs" / rid / "attempt-01-f1.stub/validation.json").read_text()
    )
    check(
        "run with request failures is execution-valid",
        rc == 0 and v["execution_valid"],
        "; ".join(v["reasons"]),
    )
    check(
        "completion rate below 1 recorded with failure count",
        v["completion_rate"] < 1
        and v["failed_requests"] == 20 // 3
        and "request_failures" in v["flags"],
    )
    check(
        "latency computed over successful requests only",
        v["ttft_ms"]["n"] == v["successful_requests"] == 20 - 20 // 3,
    )
    check(
        "throughput counts successful requests only",
        abs(v["achieved_throughput_req_s"] * v["duration_s"] - v["successful_requests"])
        < 1e-6,
    )
    rc, out = h.run(camp, RUNS="wl1-x2", PBS_JOBID="f2.stub")
    check(
        "valid overload run is not rerun",
        rc == 0 and attempts(camp, rid) == ["attempt-01-f1.stub"],
    )
    h.analyze(
        "--expected-commit",
        h.commit,
        "--campaign-root",
        str(camp),
        "--output",
        str(work / "failures.json"),
        "--allow-incomplete",
    )
    s = json.loads((work / "failures.json").read_text())
    check(
        "campaign reports request failures separately from completeness",
        s["runs_with_request_failures"] == [rid] and not s["all_requests_succeeded"],
    )


def test_invalid_executions(h, work):
    camp = work / "c-invalid" / CAMPAIGN
    rc, out = h.run(camp, RUNS="wl1-x0.5", STUB_EAGER=1, PBS_JOBID="e1.stub")
    v = json.loads(
        (
            camp / "runs/wl1-x0.5-seed0-rep1/attempt-01-e1.stub/validation.json"
        ).read_text()
    )
    check(
        "eager-mode workers make the attempt invalid",
        rc != 0 and any("enforce_eager=True" in x for x in v["reasons"]),
    )

    rc, out = h.run(camp, RUNS="wl1-x3", STUB_PROXY_EXIT_AFTER=5, PBS_JOBID="p1.stub")
    a = camp / "runs/wl1-x3-seed0-rep1/attempt-01-p1.stub"
    check(
        "proxy crash during benchmark makes the attempt invalid",
        rc != 0
        and (a / "INCOMPLETE").exists()
        and "exited during the benchmark" in (a / "console.log").read_text(),
    )
    check("ports free after proxy crash", ports_free())

    rc, out = h.run(camp, RUNS="wl2-x3", STUB_PROXY_KEEPALIVE=5.0, PBS_JOBID="k1.stub")
    v = json.loads(
        (camp / "runs/wl2-x3-seed0-rep1/attempt-01-k1.stub/validation.json").read_text()
    )
    check(
        "proxy without the keep-alive fix makes the attempt invalid",
        rc != 0 and "proxy keepalive_expiry_s=5.0" in v["reasons"],
        v["reasons"],
    )

    h.busy.touch()
    rc, out = h.run(camp, RUNS="wl2-x1", PBS_JOBID="g1.stub")
    h.busy.unlink()
    a = camp / "runs/wl2-x1-seed0-rep1/attempt-01-g1.stub"
    check(
        "busy GPU prevents the run and marks it INCOMPLETE",
        rc != 0 and (a / "INCOMPLETE").exists() and not (a / "prefill.log").exists(),
    )


def test_campaign_isolation(h, work):
    base = work / "c-iso"
    rc, out = h.run(base / "b0-official-seed0", RUNS="wl1-x1")
    check(
        "pre-fix campaign root name is refused",
        rc != 0
        and "must be named" in out
        and not (base / "b0-official-seed0").exists(),
    )
    unmarked = base / "a" / CAMPAIGN
    (unmarked / "runs").mkdir(parents=True)
    rc, out = h.run(unmarked, RUNS="wl1-x1")
    check(
        "existing root without campaign.json is refused",
        rc != 0 and "without campaign.json" in out,
    )
    other = base / "b" / CAMPAIGN
    other.mkdir(parents=True)
    (other / "campaign.json").write_text('{"campaign": "b0-official-seed0"}')
    rc, out = h.run(other, RUNS="wl1-x1")
    check("root of another campaign is refused", rc != 0 and "belongs to" in out)
    rc, out = h.run(
        base / "c" / CAMPAIGN, RUNS="wl1-x1", VLLM_HTTP_TIMEOUT_KEEP_ALIVE=2
    )
    check(
        "changed server keep-alive is refused",
        rc != 0 and "VLLM_HTTP_TIMEOUT_KEEP_ALIVE" in out,
    )
    check(
        "no runs written by refused jobs",
        not any(any((base / x / CAMPAIGN / "runs").glob("*")) for x in ("b", "c")),
    )
    r = h.analyze(
        "--expected-commit",
        h.commit,
        "--campaign-root",
        str(other),
        "--output",
        str(work / "iso.json"),
        "--allow-incomplete",
    )
    check(
        "report refuses a root of another campaign",
        r.returncode != 0 and "belongs to" in r.stderr,
    )


def test_failure_classification(h, work):
    camp = work / "c-class" / CAMPAIGN

    def validation(cid, job):
        a = camp / "runs" / f"{cid}-seed0-rep1" / f"attempt-01-{job}"
        return json.loads((a / "validation.json").read_text())

    rc, out = h.run(
        camp,
        RUNS="wl1-x2",
        STUB_PROXY_TRANSPORT_EVERY=4,
        STUB_KV_EXPIRED=5,
        PBS_JOBID="k1.stub",
    )
    v = validation("wl1-x2", "k1.stub")
    fc = v["failure_classification"]
    check(
        "proxy transport failure run stays execution-valid",
        rc == 0 and v["execution_valid"],
        "; ".join(v["reasons"]),
    )
    check(
        "decode-leg transport errors classified as proxy transport errors",
        fc["proxy"]["transport"] == 5
        and fc["proxy"]["by_leg"]["decode"] == {"transport": 5}
        and fc["client_errors"] == {"truncated_stream": 5},
        json.dumps(fc["proxy"]),
    )
    check(
        "KV lease expiry potentially explained by proxy errors, not NIXL",
        "kv_lease_expiry_potentially_explained_by_proxy" in v["flags"]
        and "nixl_transfer_failure" not in v["flags"]
        and fc["kv_lease_expiry"]["log_events"] == {"prefill:kv_lease_expired": 5},
        v["flags"],
    )
    rc, out = h.run(camp, RUNS="wl1-x2", PBS_JOBID="k1b.stub")
    check(
        "valid run with proxy transport failures is not rerun",
        rc == 0
        and [p.name for p in (camp / "runs/wl1-x2-seed0-rep1").iterdir()]
        == ["attempt-01-k1.stub"],
    )

    rc, out = h.run(camp, RUNS="wl1-x3", STUB_NIXL_FAILED=2, PBS_JOBID="k2.stub")
    v = validation("wl1-x3", "k2.stub")
    check(
        "NIXL transfer failures classified separately",
        v["flags"] == ["nixl_transfer_failure"]
        and v["failure_classification"]["nixl_transfer_failures"]["total"] == 2,
        v["flags"],
    )

    rc, out = h.run(camp, RUNS="wl1-x4", STUB_KV_EXPIRED=3, PBS_JOBID="k3.stub")
    v = validation("wl1-x4", "k3.stub")
    check(
        "lease expiry without proxy errors is unexplained",
        v["flags"] == ["kv_lease_expiry_unexplained"],
        v["flags"],
    )

    h.analyze(
        "--expected-commit",
        h.commit,
        "--campaign-root",
        str(camp),
        "--output",
        str(work / "class.json"),
        "--allow-incomplete",
    )
    header = (work / "class-runs.csv").read_text().splitlines()[0].split(",")
    check(
        "runs CSV carries the classification columns",
        {
            "proxy_transport_errors",
            "kv_expired_requests",
            "nixl_transfer_failures",
            "prefill_nixl_failed",
        }
        <= set(header),
    )


def test_posthoc_tamper(h, work, full):
    rid = "wl1-x1-seed0-rep2"
    src = (
        next((full / "runs" / rid).iterdir())
        if (full / "runs" / rid).exists()
        else None
    )
    if src is None:
        rid = "wl1-x1-seed0-rep1"
        src = next((work / "c-recovery" / CAMPAIGN / "runs" / rid).glob("attempt-02-*"))
    for name, mutate, reason in (
        (
            "arrivals",
            lambda d: (d / "arrivals.json").write_text("[]\n"),
            "frozen trace",
        ),
        ("tokens", lambda d: _edit_result(d, "output_tokens", 15), "output length"),
        ("index", lambda d: _edit_result(d, "request_index", 0), "exactly once"),
        (
            "commit",
            lambda d: (d / "git-commit.txt").write_text("0" * 40 + "\n"),
            "commit",
        ),
    ):
        dst = work / "c-tamper" / "runs" / rid / f"attempt-01-{name}"
        shutil.copytree(src, dst)
        (dst / "validation.json").unlink(missing_ok=True)
        mutate(dst)
        r = h.analyze("--expected-commit", h.commit, "--validate-attempt", str(dst))
        check(
            f"post-hoc {name} tampering detected",
            r.returncode == 1 and reason in r.stdout,
            r.stdout.splitlines()[1:2],
        )


def test_retrospective(h, work, full):
    """The retrospective analysis is read-only and agrees with the report."""
    script = h.root / "analysis/retrospective_official.py"

    def run(*extra):
        return subprocess.run(
            [
                h.python,
                "-B",
                str(script),
                "--root",
                str(h.root),
                "--manifest",
                str(h.root / "configs/official-conditions.json"),
                "--campaign-root",
                str(full),
                "--expected-commit",
                h.commit,
                *extra,
            ],
            capture_output=True,
            text=True,
        )

    before = {str(p): sha(p) for p in sorted(full.rglob("*")) if p.is_file()}
    out = work / "retrospective"
    r = run("--output-dir", str(out))
    after = {str(p): sha(p) for p in sorted(full.rglob("*")) if p.is_file()}
    check("retrospective exits 0", r.returncode == 0, (r.stderr or r.stdout)[-300:])
    check("retrospective leaves every campaign file unchanged", before == after)
    if r.returncode:
        return
    s = json.loads((out / "retrospective-summary.json").read_text())
    official = json.loads((work / "full-summary.json").read_text())
    selected = {x["run_id"]: x["selected"] for x in official["runs"] if x["selected"]}
    check(
        "retrospective self-check reports the campaign unchanged",
        s["checks"]["read_only"]["campaign_unchanged"],
    )

    def same(run):
        sel = selected[run["run_id"]]
        ttft = run["latency_ms"]["ttft"]
        return (
            abs(ttft["p99"] - sel["ttft_ms"]["p99"]) < 1e-9
            and ttft["n"] == sel["ttft_ms"]["n"]
            and run["timing"]["dispatch_qps"] == sel["dispatch_qps"]
        )

    check(
        "retrospective latency and dispatch QPS equal the official report",
        len(s["runs"]) == len(selected) and all(same(run) for run in s["runs"]),
    )
    check(
        "NIXL counters are reported as present zeros, not missing",
        all(
            run["workers"][role]["nixl"]["failed_transfers"]["status"] == "zero"
            for run in s["runs"]
            for role in ("prefill", "decode")
        ),
    )
    envs = s["environment"]["by_repetition"]
    check(
        "an empty git-status.txt is reported as a clean tree",
        bool(envs) and all(e["git_status_clean"] is True for e in envs.values()),
        {k: e["git_status_clean"] for k, e in envs.items()},
    )
    check(
        "no largest TTFT component without a usable decomposition",
        all(
            run["ttft_breakdown"].get("largest_component") is None
            or run["ttft_breakdown"]["usable_for_attribution"]
            for run in s["runs"]
        ),
    )
    latency = [
        f"{m}_{stat}_ms"
        for m in ("ttft", "tpot", "jct")
        for stat in ("mean", "p50", "p95", "p99")
    ]
    with open(out / "conditions.csv") as f:
        cond_cols = set(next(csv.reader(f)))
    with open(out / "table_main.csv") as f:
        main_cols = set(next(csv.reader(f)))
    titles = [
        f"{m} {stat}"
        for m in ("TTFT", "TPOT", "JCT")
        for stat in ("mean", "P50", "P95", "P99")
    ]
    check(
        "every latency mean, P50, P95 and P99 is exported with SD, n and CI",
        all(
            f"{name}_{stat}" in cond_cols
            for name in latency
            for stat in ("n", "mean", "sd", "t_crit", "ci95_low", "ci95_high")
        )
        and all(f"{t} (ms)" in main_cols and f"{t} 95% CI" in main_cols for t in titles)
        and all(name in s["conditions"][0] for name in latency),
        sorted(n for n in latency if f"{n}_ci95_low" not in cond_cols),
    )
    flagged = {
        i["finding"].split()[0]: i["evidence"]
        for i in s["issues"]
        if "deviates systematically" in i["finding"]
    }
    expected = {
        row["repetition"]
        for row in s["repetition_effects"]
        if any(
            abs(v) > 0.05
            for k, v in row.items()
            if k.endswith("_mean_rel_dev") and v is not None
        )
    }
    check(
        "repetition deviation screen ignores observation counts",
        set(flagged) == expected
        and not any(k.endswith("_n") for ev in flagged.values() for k in ev),
        {"flagged": sorted(flagged), "expected": sorted(expected)},
    )
    empty = [c for c in s["conditions"] if c["runs_valid"] == 0]
    report = (out / "report.md").read_text()
    if official["complete"]:
        check(
            "complete campaign: every condition is marked complete",
            all(c["data_status"] == "complete" for c in s["conditions"])
            and "INCOMPLETE CAMPAIGN" not in report,
        )
    else:
        check(
            "incomplete campaign: report and issues mark it incomplete",
            "INCOMPLETE CAMPAIGN" in report
            and any(
                i["area"] == "completeness" and i["severity"] == "critical"
                for i in s["issues"]
            ),
        )
        check(
            "conditions without valid runs are unavailable, not zero",
            bool(empty)
            and all(
                c["data_status"] == "no valid runs"
                and c["ttft_mean_ms"]["n"] == 0
                and c["ttft_mean_ms"]["mean"] is None
                and c["bottleneck"]["missing_evidence"][0] == "runs"
                for c in empty
            ),
            [c["condition"] for c in empty],
        )
    r2 = run("--output-dir", str(out))
    r3 = run("--output-dir", str(full / "retrospective"))
    check(
        "retrospective refuses an existing or in-campaign output directory",
        r2.returncode != 0
        and r3.returncode != 0
        and not (full / "retrospective").exists(),
    )


def test_tpot_investigation(h, work, full):
    """The TPOT investigation is read-only and agrees with the retrospective."""
    out = work / "tpot-investigation"
    before = {str(p): sha(p) for p in sorted(full.rglob("*")) if p.is_file()}
    r = subprocess.run(
        [
            h.python,
            "-B",
            str(h.root / "analysis/tpot_investigation.py"),
            "--root",
            str(h.root),
            "--manifest",
            str(h.root / "configs/official-conditions.json"),
            "--campaign-root",
            str(full),
            "--expected-commit",
            h.commit,
            "--output-dir",
            str(out),
            "--bootstrap",
            "200",
        ],
        capture_output=True,
        text=True,
    )
    after = {str(p): sha(p) for p in sorted(full.rglob("*")) if p.is_file()}
    check(
        "TPOT investigation exits 0", r.returncode == 0, (r.stderr or r.stdout)[-300:]
    )
    check("TPOT investigation leaves every campaign file unchanged", before == after)
    if r.returncode:
        return
    t = json.loads((out / "tpot-investigation.json").read_text())
    retro = json.loads((work / "retrospective/retrospective-summary.json").read_text())
    p95 = {x["run_id"]: x["latency_ms"]["tpot"]["p95"] for x in retro["runs"]}
    focus = t["focus_runs"].get("wl1-x2", [])
    check(
        "TPOT investigation P95 per run equals the retrospective",
        bool(focus)
        and all(
            abs(f["client_tpot_ms"]["p95"] - p95[f["run_id"]]) < 1e-9 for f in focus
        ),
    )
    check(
        "TPOT uncertainty covers every condition with SD and bootstrap SE",
        {row["condition"] for row in t["uncertainty"]}
        == {c["condition"] for c in retro["conditions"]}
        and all(
            row["se_request"] is not None for row in t["uncertainty"] if row["n_runs"]
        ),
    )
    check(
        "cluster bootstrap with too few clusters is unavailable, not zero",
        all(
            row["se_time_block"] is None and row["sd_over_se_time_block"] is None
            for row in t["uncertainty"]
            if row["time_blocks_min"] is not None and row["time_blocks_min"] < 10
        ),
    )


def test_b0_figures(h, work, full):
    """Publication tables and figures come from the retrospective alone."""
    retro = work / "retrospective"
    out = work / "b0-figures"
    inputs = {str(p): sha(p) for p in sorted(retro.rglob("*")) if p.is_file()}
    campaign = {str(p): sha(p) for p in sorted(full.rglob("*")) if p.is_file()}
    r = subprocess.run(
        [
            h.python,
            "-B",
            str(h.root / "analysis/b0_figures.py"),
            "--retrospective-dir",
            str(retro),
            "--tpot-dir",
            str(work / "tpot-investigation"),
            "--output-dir",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    check("B0 figures exit 0", r.returncode == 0, (r.stderr or r.stdout)[-300:])
    check(
        "B0 figures leave the retrospective and campaign unchanged",
        inputs == {str(p): sha(p) for p in sorted(retro.rglob("*")) if p.is_file()}
        and campaign
        == {str(p): sha(p) for p in sorted(full.rglob("*")) if p.is_file()},
    )
    if r.returncode:
        return
    svgs = sorted(out.glob("fig_*.svg"))
    names = {p.name for p in svgs}
    expected = {
        f"fig_{wl}_{cls}.svg"
        for wl in ("wl1", "wl2")
        for cls in ("primary", "secondary", "diagnostic")
    }
    parsed = all(ET.parse(p).getroot().tag.endswith("svg") for p in svgs)
    check("B0 figures: six valid SVG figures", names == expected and parsed)
    rows_ok = True
    for wl in ("wl1", "wl2"):
        for cls in ("primary", "secondary", "diagnostic"):
            with open(out / f"table_{wl}_{cls}.csv") as f:
                rows = list(csv.DictReader(f))
            rows_ok &= len(rows) == 6 and all(
                "±" in v or v == "n/a" for v in list(rows[0].values())[3:]
            )
    check("B0 figures: one six-load table per workload and class", rows_ok)
    notes = (out / "notes.md").read_text()
    check(
        "B0 notes document WL1 2x TPOT variability as unconfirmed",
        "WL1 at 2x load: TPOT variability (cause unconfirmed)" in notes
        and "has not been confirmed" in notes
        and "tpot_p95_ms" in notes,
    )


def _edit_result(d, key, value):
    data = json.loads((d / "result.json").read_text())
    data["results"][1][key] = value
    (d / "result.json").write_text(json.dumps(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", type=Path, required=True)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="3 conditions per repetition instead of all 12",
    )
    parser.add_argument(
        "--python", default=os.environ.get("WORKLOAD_PYTHON", sys.executable)
    )
    args = parser.parse_args()
    if not ports_free():
        raise SystemExit("Ports 8100/8200/8192 must be free")
    args.workdir.mkdir()
    work = args.workdir.resolve()
    h = Harness(work, args.python)
    h.setup()
    test_freeze(h)
    test_commit_and_preflight(h, work)
    full = test_full_campaign(h, work, args.quick)
    test_recovery(h, work)
    test_sigterm(h, work)
    test_request_failures(h, work)
    test_invalid_executions(h, work)
    test_campaign_isolation(h, work)
    test_failure_classification(h, work)
    test_posthoc_tamper(h, work, full)
    test_retrospective(h, work, full)
    test_tpot_investigation(h, work, full)
    test_b0_figures(h, work, full)
    failed = [name for name, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} checks passed")
    for name in failed:
        print(f"  FAILED: {name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
