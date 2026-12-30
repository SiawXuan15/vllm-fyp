# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch matrix of the E1 correctness jobs, through the real launcher.

    python research/prefill_pd/tests/run_launch_matrix_regression.py \\
        [--serve-e1 PATH] [--keep]

Runs validate-e1-pdd.pbs (eager and mixed) and validate-e1-compiled.pbs end to
end in a scratch home, with stub GPU tools, servers and clients, so the real
serve-e1.sh receives exactly the environment each job passes. Every launch is
recorded (argv and environment) and checked: execution mode, hybrid-prefill
implementation and chunk size per role, probe settings, compile caches and
proxy. Also checks that invalid prefill configurations are rejected and that
decode and proxy ignore inherited hybrid-prefill settings. ``--serve-e1``
substitutes another launcher (for example a previous commit's) to show what
it would do. Runs in about a minute; needs git and bash, no GPU.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import regex as re

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
E1_REPO = ROOT.parents[1]
B0_REPO = Path(os.environ.get("B0_REPO", Path.home() / "vllm"))
PIN = "b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0"
FAILURES: list[str] = []
OLD_BASH = False

# Session -> (prefill chunk, prefill impl), as the jobs' session loops.
PDD_JOB = {
    "off-a": (0, "eager"),
    "on": (4096, "eager"),
    "off-b": (0, "eager"),
    "ctrl": (0, "eager"),
    "direct-off": (0, "eager"),
    "direct-on": (4096, "eager"),
}
COMPILED_JOB = {
    "off-a": (0, "eager"),
    "op": (0, "op"),
    "on": (4096, "op"),
    "off-b": (0, "eager"),
    "ctrl": (0, "eager"),
    "direct-off": (0, "eager"),
    "direct-op": (0, "op"),
    "direct-on": (4096, "op"),
}
HOSTILE = {  # inherited settings that must never reach decode or proxy
    "VLLM_HYBRID_PREFILL_IMPL": "op",
    "VLLM_HYBRID_PREFILL_CHUNK_SIZE": "4096",
}


def check(name: str, ok: bool, detail="") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}{f': {detail}' if detail else ''}")
    if not ok:
        FAILURES.append(name)


def write(path: Path, text: str, mode: int = 0o755) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(mode)


def git(*args, cwd: Path) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def make_env(tmp: Path, serve_e1: Path | None) -> tuple[Path, Path, Path]:
    """A scratch home with stub tools, an E1 clone and a minimal B0 repo."""
    home, stubs = tmp / "home", tmp / "stubs"
    py = sys.executable
    write(stubs / "uname", "#!/bin/bash\necho Linux\n")
    write(stubs / "setsid", '#!/bin/bash\nexec "$@"\n')
    write(stubs / "timeout", '#!/bin/bash\nshift\nexec "$@"\n')
    write(stubs / "curl", "#!/bin/bash\nexit 0\n")
    write(stubs / "sha256sum", "#!/bin/bash\nexit 0\n")
    write(
        stubs / "nvidia-smi",
        '#!/bin/bash\n[[ "$*" == *--query-gpu=memory.used* ]] && echo 0\nexit 0\n',
    )
    server = f"""#!{py} -I
import json, os, sys
keys = ("VLLM_", "E1_", "TORCH_", "CUDA_")
out = ""
for get in (lambda: os.readlink("/proc/self/fd/1"),
            lambda: __import__("fcntl").fcntl(1, __import__("fcntl").F_GETPATH,
                                              bytes(1024)).split(b"\\0")[0].decode()):
    try:
        out = get()
        break
    except (AttributeError, OSError):
        pass
rec = {{"argv": sys.argv[1:], "stdout": out,
        "env": {{k: v for k, v in os.environ.items() if k.startswith(keys)}}}}
with open(os.environ["STUB_LAUNCH_LOG"], "a") as f:
    f.write(json.dumps(rec) + "\\n")
"""
    client = f"""#!{py} -I
import sys
args = sys.argv[1:]
if "-" in args:
    sys.stdin.read()
if "--output" in args:
    open(args[args.index("--output") + 1], "w").write("{{}}")
"""
    clone = tmp / "e1"
    subprocess.run(
        ["git", "clone", "-q", "--shared", "--no-checkout", str(E1_REPO), str(clone)],
        check=True,
    )
    git(
        "checkout",
        "-q",
        "--detach",
        git("rev-parse", "HEAD", cwd=E1_REPO).strip(),
        cwd=clone,
    )
    shutil.rmtree(clone / "research")
    shutil.copytree(
        E1_REPO / "research",
        clone / "research",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    if serve_e1:
        shutil.copy(serve_e1, clone / "research/prefill_pd/scripts/serve-e1.sh")
    (clone / "e1-artifacts.paths").write_text("stub\n")

    b0 = tmp / "b0"
    for rel in (
        "research/prefill_pd/proxy/research_proxy.py",
        "research/prefill_pd/configs/official-conditions.json",
    ):
        (b0 / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(B0_REPO / rel, b0 / rel)
    (b0 / "research/prefill_pd/workloads/generated").mkdir(parents=True)
    git("init", "-q", cwd=b0)
    git("add", "-A", cwd=b0)
    git(
        "-c",
        "user.name=stub",
        "-c",
        "user.email=stub@example.invalid",
        "commit",
        "-q",
        "-m",
        "stub",
        cwd=b0,
    )
    write(b0 / ".venv/bin/python", server)

    fyp = home / "fyp"
    fyp.mkdir(parents=True)
    (fyp / "vllm-e1").symlink_to(clone)
    (fyp / "vllm-fyp").symlink_to(b0)
    write(fyp / "activate-build.sh", "", 0o644)
    write(
        fyp / "b0.env",
        "\n".join(
            f"export {k}={v}"
            for k, v in {
                "MODEL": "/models/stub",
                "DTYPE": "bfloat16",
                "MAX_MODEL_LEN": "65536",
                "MAX_BATCHED_TOKENS": "8192",
                "MAX_NUM_SEQS": "64",
                "GPU_MEMORY_UTILIZATION": "0.90",
                "UCX_TLS": "stub",
                "UCX_NET_DEVICES": "stub",
            }.items()
        )
        + "\n",
        0o644,
    )
    write(home / ".venvs/prefill-workloads/bin/python", client)
    return home, stubs, clone


def run_job(home, stubs, clone, job, mode, tag, extra_env=None) -> dict:
    log = home / f"launches-{tag}.jsonl"
    log.write_text("")
    env = {
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(home),
        "PBS_JOBID": f"test-{tag}",
        "CUDA_VISIBLE_DEVICES": "0,1",
        "STUB_LAUNCH_LOG": str(log),
        **(extra_env or {}),
    }
    if mode:
        env["E1_EXEC_MODE"] = mode
    run = subprocess.run(
        ["bash", str(clone / "research/prefill_pd/scripts" / job)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    out_root = "e1-compiled-validation" if "compiled" in job else "e1-pdd-validation"
    status_path = home / "fyp" / out_root / f"test-{tag}" / "sessions.json"
    launches = [json.loads(x) for x in log.read_text().splitlines()]
    for r in launches:  # <result>/<session>/<role>.log, as the job redirects
        out = Path(r["stdout"])
        r["session"], r["role"] = out.parent.name, out.stem
    order = {
        (n, role): i
        for i, (n, role, *_) in enumerate(
            expected(COMPILED_JOB if "compiled" in job else PDD_JOB, mode or "compiled")
        )
    }
    launches.sort(key=lambda r: order.get((r["session"], r["role"]), len(order)))
    return {
        "code": run.returncode,
        "stderr": run.stderr,
        "launches": launches,
        "sessions": json.loads(status_path.read_text()) if status_path.exists() else {},
    }


def expected(job_sessions: dict, mode: str) -> list[tuple]:
    out = []
    for name, (chunk, impl) in job_sessions.items():
        roles = (
            ("prefill",)
            if name.startswith("direct")
            else ("prefill", "decode", "proxy")
        )
        out += [(name, role, chunk if role == "prefill" else 0, impl) for role in roles]
    return out


def old_bash() -> bool:
    out = subprocess.run(
        ["bash", "-c", "echo ${BASH_VERSINFO[0]} ${BASH_VERSINFO[1]}"],
        capture_output=True,
        text=True,
    ).stdout.split()
    return (int(out[0]), int(out[1])) < (4, 4)


# bash < 4.4 treats an empty "${arr[@]}" as unbound under set -u; the jobs hit
# this only after their last session (failed[@]) and in the exit trap (PIDS[@]).
OLD_BASH_ONLY = re.compile(r"line \d+: (failed|PIDS)\[@\]: unbound variable")


def job_ok(result: dict) -> bool:
    completed = bool(result["sessions"]) and set(result["sessions"].values()) == {
        "completed"
    }
    if result["code"] == 0:
        return completed
    lines = [x for x in result["stderr"].splitlines() if x.strip()]
    return (
        completed
        and OLD_BASH
        and bool(lines)
        and all(OLD_BASH_ONLY.search(x) for x in lines)
    )


def verify(result: dict, job_sessions: dict, mode: str, label: str) -> None:
    want = expected(job_sessions, mode)
    got = [(r["session"], r["role"]) for r in result["launches"]]
    check(
        f"{label}:job_completed_all_sessions",
        job_ok(result),
        (result["code"], result["sessions"], result["stderr"][-400:]),
    )
    check(
        f"{label}:launch_count_{len(want)}",
        got == [(n, r) for n, r, *_ in want],
        f"{len(got)} launches; missing "
        f"{sorted({(n, r) for n, r, *_ in want} - set(got))}",
    )
    by_key = {(r["session"], r["role"]): r for r in result["launches"]}
    problems = []
    for name, role, chunk, impl in want:
        r = by_key.get((name, role))
        if r is None:
            problems.append(f"{name}/{role}: not launched")
            continue
        env, argv = r["env"], r["argv"]
        eager_flag = "--enforce-eager" in argv
        want_eager = mode == "eager" or (mode == "mixed" and role == "prefill")
        if role != "proxy" and eager_flag != want_eager:
            problems.append(f"{name}/{role}: enforce_eager={eager_flag}")
        want_chunk = str(chunk) if role != "proxy" else None
        if env.get("VLLM_HYBRID_PREFILL_CHUNK_SIZE") != want_chunk:
            problems.append(
                f"{name}/{role}: chunk={env.get('VLLM_HYBRID_PREFILL_CHUNK_SIZE')}"
            )
        want_impl = (
            "op"
            if (mode == "compiled" and role == "prefill" and impl == "op")
            else None
        )
        if env.get("VLLM_HYBRID_PREFILL_IMPL") != want_impl:
            problems.append(
                f"{name}/{role}: impl={env.get('VLLM_HYBRID_PREFILL_IMPL')}"
            )
        if (env.get("E1_PROBE_OP") == "1") != (want_impl == "op"):
            problems.append(f"{name}/{role}: probe_op={env.get('E1_PROBE_OP')}")
        if role == "proxy":
            proxy = "research_proxy.py" if mode != "eager" else "toy_proxy_server.py"
            if not argv or not argv[0].endswith(proxy):
                problems.append(f"{name}/proxy: {argv[:1]}")
        if mode == "compiled" and role != "proxy":
            arm = (
                "on"
                if chunk_of(job_sessions, name)
                else ("op" if impl == "op" else "off")
            )
            if not env.get("VLLM_CACHE_ROOT", "").endswith(f"vllm-cache/{arm}"):
                problems.append(f"{name}/{role}: cache={env.get('VLLM_CACHE_ROOT')}")
            if env.get("TORCH_LOGS") != "recompiles":
                problems.append(f"{name}/{role}: TORCH_LOGS={env.get('TORCH_LOGS')}")
            if (env.get("E1_PROBE_STEPS"), env.get("E1_PROBE_MODULES")) != ("1", "0"):
                problems.append(f"{name}/{role}: probe steps/modules")
        if mode == "compiled" and "--cudagraph-metrics" not in argv and role != "proxy":
            problems.append(f"{name}/{role}: no --cudagraph-metrics")
    check(f"{label}:every_launch_as_specified", not problems, problems[:8])


def chunk_of(job_sessions: dict, name: str) -> int:
    return job_sessions[name][0]


def serve(home, stubs, clone, role, env_extra) -> subprocess.CompletedProcess:
    """serve-e1.sh alone, for rejection and inheritance checks."""
    log = home / "single.jsonl"
    log.write_text("")
    env = {
        "PATH": f"{stubs}:/usr/bin:/bin",
        "HOME": str(home),
        "STUB_LAUNCH_LOG": str(log),
        "E1_REPO": str(clone),
        "E1_PY": str(home / "fyp/vllm-fyp/.venv/bin/python"),
        "E1_PIN": PIN,
        "MODEL": "/models/stub",
        "DTYPE": "bfloat16",
        "MAX_MODEL_LEN": "65536",
        "MAX_BATCHED_TOKENS": "8192",
        "MAX_NUM_SEQS": "64",
        "GPU_MEMORY_UTILIZATION": "0.90",
        "E1_GPU": "0",
        "E1_RESEARCH_PROXY": "/x/research_proxy.py",
        **env_extra,
    }
    run = subprocess.run(
        ["bash", str(clone / "research/prefill_pd/scripts/serve-e1.sh"), role],
        env=env,
        capture_output=True,
        text=True,
    )
    run.launch = [json.loads(x) for x in log.read_text().splitlines()]
    return run


def check_single(home, stubs, clone) -> None:
    rejected = {
        "compiled_eager_impl_with_chunk": {
            "E1_EXEC_MODE": "compiled",
            "E1_PREFILL_CHUNK_SIZE": "4096",
        },
        "op_in_eager_mode": {"E1_PREFILL_IMPL": "op", "E1_PREFILL_CHUNK_SIZE": "0"},
        "op_in_mixed_mode": {
            "E1_EXEC_MODE": "mixed",
            "E1_PREFILL_IMPL": "op",
            "E1_PREFILL_CHUNK_SIZE": "0",
        },
        "unknown_impl": {
            "E1_EXEC_MODE": "compiled",
            "E1_PREFILL_IMPL": "fast",
            "E1_PREFILL_CHUNK_SIZE": "0",
        },
        "unknown_mode": {"E1_EXEC_MODE": "fast", "E1_PREFILL_CHUNK_SIZE": "0"},
        "negative_chunk": {
            "E1_EXEC_MODE": "compiled",
            "E1_PREFILL_IMPL": "op",
            "E1_PREFILL_CHUNK_SIZE": "-1",
        },
        "non_numeric_chunk": {
            "E1_EXEC_MODE": "compiled",
            "E1_PREFILL_IMPL": "op",
            "E1_PREFILL_CHUNK_SIZE": "4k",
        },
    }
    for name, extra in rejected.items():
        run = serve(home, stubs, clone, "prefill", extra)
        check(
            f"reject:prefill_{name}",
            run.returncode != 0 and not run.launch,
            (run.returncode, run.stderr.strip()[-120:]),
        )
    for mode in ("eager", "mixed", "compiled"):
        for role in ("decode", "proxy"):
            run = serve(
                home,
                stubs,
                clone,
                role,
                {
                    "E1_EXEC_MODE": mode,
                    "E1_PREFILL_CHUNK_SIZE": "4096",
                    "E1_PROXY": "research",
                    "E1_LAUNCH_RECORD": "1",
                    **HOSTILE,
                },
            )
            env = run.launch[0]["env"] if run.launch else {}
            record = next(
                (
                    json.loads(x.split(" ", 1)[1])
                    for x in run.stdout.splitlines()
                    if x.startswith("E1_LAUNCH ")
                ),
                {},
            )
            ok = (
                run.returncode == 0
                and len(run.launch) == 1
                and "VLLM_HYBRID_PREFILL_IMPL" not in env
                and env.get("VLLM_HYBRID_PREFILL_CHUNK_SIZE")
                == ("0" if role == "decode" else None)
                and record.get("chunk") == 0
                and record.get("prefill_impl", "none") == "none"
            )
            check(
                f"inherit:{mode}_{role}_ignores_hybrid_settings",
                ok,
                (run.returncode, env, record, run.stderr.strip()[-120:]),
            )
    run = serve(
        home,
        stubs,
        clone,
        "prefill",
        {"E1_EXEC_MODE": "eager", "E1_PREFILL_CHUNK_SIZE": "0", **HOSTILE},
    )
    env = run.launch[0]["env"] if run.launch else {}
    check(
        "inherit:eager_prefill_drops_inherited_op",
        run.returncode == 0
        and "VLLM_HYBRID_PREFILL_IMPL" not in env
        and env.get("VLLM_HYBRID_PREFILL_CHUNK_SIZE") == "0",
        env,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve-e1", type=Path)
    parser.add_argument("--keep", action="store_true")
    args = parser.parse_args()
    global OLD_BASH
    OLD_BASH = old_bash()
    if OLD_BASH:
        print(
            "note: bash < 4.4; the jobs' known empty-array errors after the last "
            "session are tolerated, everything else is checked"
        )
    tmp = Path(tempfile.mkdtemp(prefix="e1-launch-matrix-"))
    try:
        home, stubs, clone = make_env(tmp, args.serve_e1)
        jobs = [
            ("validate-e1-pdd.pbs", "eager", PDD_JOB, "eager", None),
            ("validate-e1-pdd.pbs", "mixed", PDD_JOB, "mixed", None),
            ("validate-e1-compiled.pbs", None, COMPILED_JOB, "compiled", None),
            ("validate-e1-pdd.pbs", "eager", PDD_JOB, "eager-inherited", HOSTILE),
            (
                "validate-e1-compiled.pbs",
                None,
                COMPILED_JOB,
                "compiled-inherited",
                {**HOSTILE, "E1_PREFILL_IMPL": "op"},
            ),
        ]
        for job, mode, sessions, tag, extra in jobs:
            result = run_job(home, stubs, clone, job, mode, tag, extra)
            verify(result, sessions, mode or "compiled", tag)
            print(
                f"  {tag}: {len(result['launches'])} launches; exit {result['code']}; "
                f"sessions {result['sessions']}"
            )
        check_single(home, stubs, clone)
    finally:
        if args.keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp)
    print(f"{'FAILED' if FAILURES else 'PASSED'}: {len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
