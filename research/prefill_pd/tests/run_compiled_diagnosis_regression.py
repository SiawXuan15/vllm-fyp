# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local regression test of the read-only compiled E1 diagnosis.

    python -I research/prefill_pd/tests/run_compiled_diagnosis_regression.py

Builds run_compiled_regression.py's clean synthetic result, injects the
patterns of GPU job 26646690 (an inactive S1-16 token change in E1-on, a large
active delta, top-1 flips with an unavailable and a tied reference gap,
recompile lines at startup and after the first request, per-arm Inductor
caches with one differing autotuning result), runs the diagnosis and checks
that each is reported as such. It also checks that the result directory is
byte-identical afterwards and that an output directory inside it is refused.
"""

import copy
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_compiled_regression as rc  # noqa: E402

rp = rc.rp
DIAG = HERE.parent / "analysis/diagnose_e1_compiled.py"
FAILURES: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}{f': {detail}' if detail else ''}")
    if not ok:
        FAILURES.append(name)


def tree_digest(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def edit_client(root: Path, session: str, fn) -> None:
    path = root / session / "client.json"
    client = json.loads(path.read_text())
    fn({s["name"]: s for s in client["sets"]})
    path.write_text(json.dumps(client))


def inject(root: Path) -> None:
    def s1_token(sets):
        r = next(x for x in sets["S1"]["requests"] if x["id"] == "S1-16")
        r["logprobs"][1] -= 2.0**-7
        r["token_ids"][3] += 1

    edit_client(root, "on", s1_token)

    def ref_tie(sets):
        r = next(x for x in sets["D1"]["requests"] if x["id"] == "D-S2-8192")
        pos = r["prompt_logprobs"][20]
        top = min(pos, key=lambda t: pos[t][1])
        rival = next(t for t in pos if pos[t][1] == 2 and t != top)
        pos[rival] = [pos[top][0], 1]  # tied with the top-1 in the reference

    edit_client(root, "direct-off", ref_tie)

    def active(sets):
        r = next(x for x in sets["D1"]["requests"] if x["id"] == "D-S2-8192")
        tok = str(r["prompt_token_ids"][10])
        pos = r["prompt_logprobs"][10]
        pos.clear()
        pos[tok] = [-3.0, 2]
        pos["999999"] = [-0.05, 1]  # new top-1, absent from the reference
        ref = json.loads((root / "direct-off/client.json").read_text())
        rr = next(
            x
            for s in ref["sets"]
            if s["name"] == "D1"
            for x in s["requests"]
            if x["id"] == "D-S2-8192"
        )
        r["prompt_logprobs"][10][tok][0] = rr["prompt_logprobs"][10][tok][0] - 0.272
        tie = copy.deepcopy(rr["prompt_logprobs"][20])
        top = next(t for t in tie if tie[t][1] == 1)
        rival = [t for t in tie if tie[t][1] == 1 and t != top][0]
        tie[rival], tie[top] = [tie[rival][0], 1], [tie[top][0] - 0.01, 2]
        r["prompt_logprobs"][20] = tie

    edit_client(root, "direct-on", active)
    log = root / "on/prefill.log"
    log.write_text(
        log.read_text()
        + "V1231 10:00:01.000000 1 guards.py:1] [0/1] [__recompiles] Recompiling "
        "function forward_native in /x/activation.py:107\n"
        "V1231 10:00:01.000000 1 guards.py:1] [0/1] [__recompiles]     triggered by "
        "the following guard failure(s):\n"
        "INFO 12-31 10:00:05 [launcher.py:1] Application startup complete.\n"
        'INFO 12-31 10:00:09 [api.py:1] 127.0.0.1 - "POST /v1/completions" 200\n'
        "V1231 10:00:10.000000 1 guards.py:1] [1/1] [__recompiles] Recompiling "
        "function forward in /x/llama.py:1\n"
    )
    for arm, warps in (("off", 4), ("op", 4), ("on", 8)):
        d = root / "vllm-cache" / arm / "inductor_cache" / "ab"
        d.mkdir(parents=True)
        (d / "cabc.py").write_text("def triton_red_fused_add_rmsnorm_0(x):\n")
        (d / "cabc.best_config").write_text(
            json.dumps({"XBLOCK": 1, "num_warps": warps, "time_taken_ms": warps})
        )
        g = root / "vllm-cache" / arm / "torch_compile_cache" / "h" / "rank_0_0"
        g.mkdir(parents=True)
        (g / "computation_graph.py").write_text("graph\n")


def run(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(DIAG), *map(str, args)],
        capture_output=True,
        text=True,
    )


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="e1-diagnosis-regression-"))
    rp.write_datasets(work)
    root = rp.build_clean_result(work)
    inject(root)
    before = tree_digest(root)
    out = work / "diagnosis"
    res = run("--result", root, "--output-dir", out, "--compare-caches")
    check("exit_0", res.returncode == 0, res.stderr[-400:])
    check("result_unchanged", tree_digest(root) == before)
    inside = run("--result", root, "--output-dir", root / "x")
    check(
        "refuses_output_inside_result",
        inside.returncode == 2 and not (root / "x").exists(),
    )
    if res.returncode:
        print(f"FAILED: {len(FAILURES)} failure(s); work dir {work}")
        return 1
    d = json.loads((out / "diagnosis.json").read_text())

    s1 = d["inactive"]["requests"]["S1-16"]["pairs"]
    check(
        "inactive:op_vs_on_reported",
        s1["op vs on"]["fields"] == ["token_ids", "logprobs"]
        and s1["op vs on"]["first_token_divergence"] == 3
        and s1["op vs on"]["first_logprob_difference"] == 1,
        s1["op vs on"],
    )
    check("inactive:off_vs_op_identical", s1["off-a vs op"]["fields"] == [])
    check(
        "inactive:activity_recorded",
        d["inactive"]["requests"]["S1-16"]["activity"]["on"]["prefill"]["tokens_first"]
        == [16],
    )

    act = d["direct_active"]["direct-off vs direct-on"]
    top = act["largest"][0]
    check(
        "active:largest_delta_located",
        top["id"] == "D-S2-8192"
        and top["pos"] == 10
        and abs(top["delta"] - 0.272) < 1e-9
        and top["location"]["chunks"] == 2,
        top,
    )
    classes = act["flips"]["by_gap_class"]
    check("flips:unavailable_gap_classified", classes.get("unavailable") == 1, classes)
    check("flips:tie_classified", classes.get("tie_in_ref") == 1, classes)
    check(
        "flips:measured_gap_excludes_unavailable",
        act["flips"]["max_measured_gap_ref"] == 0.0,
        act["flips"]["max_measured_gap_ref"],
    )
    check("control:summarized", d["direct_control"]["all"]["positions"] > 0)

    rc_on = d["sessions"]["on"]["prefill"]["recompiles"]
    phases = [e["phase_by_line_order"] for e in rc_on["events"]]
    check("recompiles:placed", phases == ["startup", "after_first_request"], phases)
    check(
        "recompiles:none_elsewhere",
        d["sessions"]["op"]["prefill"]["recompiles"]["count"] == 0,
    )

    pairs = d["caches"]["pairs"]
    check(
        "caches:on_differs_from_op",
        pairs["op vs on"]["best_configs_differing"] == 1
        and pairs["op vs on"]["differing"][0]["kernel"]
        == "triton_red_fused_add_rmsnorm_0",
        pairs["op vs on"],
    )
    check("caches:timing_ignored", pairs["off vs op"]["best_configs_differing"] == 0)
    check(
        "caches:graphs_compared",
        pairs["op vs on"]["graph_files_identical"] == {"computation_graph.py": True},
    )
    report = (out / "report.md").read_text()
    check("report:written", "Top-1 flips" in report)
    check(
        "report:hypotheses_separated",
        "hypotheses, not findings" in report
        and "no cause is established" in d["interpretation"]["status"]
        and "Observation only" in report,
    )

    missing = work / "missing"
    missing.mkdir()
    res = run("--result", missing, "--output-dir", work / "m")
    check("missing_sessions_exit_2", res.returncode == 2)
    print(
        f"{'FAILED' if FAILURES else 'PASSED'}: {len(FAILURES)} failure(s); "
        f"work dir {work}"
    )
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
