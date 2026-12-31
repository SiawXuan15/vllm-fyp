# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local regression test of the read-only per-chunk breakdown.

    python -I research/prefill_pd/tests/run_chunk_breakdown_regression.py

Builds run_pdd_regression.py's eager synthetic result (fixed chunks) and
run_compiled_regression.py's compiled one (balanced chunks). In the compiled
result, direct-op and direct-on are made equal to direct-off, then deltas are
injected only into the second chunk of D-S2-4097 (2049 + 2048 rows), with five
top-1 flips: measured within and above the limit, tied, and unavailable with a
lower bound above (confirmed violation) and below (inconclusive) the limit.
Checks the exact placement, verdicts, limit sources, the eager comparison, the
interpretation text, that both result directories are byte-identical
afterwards and that an output directory inside either is refused.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pdd_regression as rp  # noqa: E402

TOOL = HERE.parent / "analysis/chunk_breakdown.py"
FAILURES: list[str] = []
PROMPT = "D-S2-4097"
DELTA_POSITIONS = range(2050, 2101)  # rows 2049..2099: chunk 1, offsets 0..50
FLIPS = {  # position -> (reference top dict, E1 top dict, expected verdict)
    3000: (
        {"7": [-0.1, 1], "9": [-0.2, 2]},
        {"9": [-0.05, 1], "7": [-0.15, 2]},
        "within_limit",
    ),
    3001: (
        {"7": [-0.1, 1], "9": [-0.4, 2]},
        {"9": [-0.05, 1], "7": [-0.15, 2]},
        "exceeds_limit",
    ),
    3002: (
        {"7": [-0.1, 1], "9": [-0.1, 1]},
        {"9": [-0.1, 1], "7": [-0.2, 2]},
        "within_limit",
    ),
    3003: (
        {"7": [-0.1, 1], "9": [-0.4, 2]},
        {"999": [-0.05, 1], "7": [-0.15, 2]},
        "confirmed_violation",
    ),
    3004: (
        {"7": [-0.10, 1], "9": [-0.12, 2]},
        {"999": [-0.05, 1], "7": [-0.15, 2]},
        "inconclusive",
    ),
}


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


def d1(client: dict) -> dict:
    return next(s for s in client["sets"] if s["name"] == "D1")


def top_dict(tok: str, lp: float, rank: int, top: dict, tight: bool) -> dict:
    """The prompt token plus five top entries; tight puts rank 5 close to 1."""
    out = {tok: [lp, rank], **top}
    fill = [-0.14, -0.16, -0.18] if tight else [-0.5, -0.6, -0.7]
    for i, t in enumerate(("10", "11", "12")):
        out.setdefault(t, [fill[i], 3 + i])
    return out


def inject(root: Path) -> None:
    ref_path = root / "direct-off/client.json"
    ref = json.loads(ref_path.read_text())
    r = next(x for x in d1(ref)["requests"] if x["id"] == PROMPT)
    other = json.loads(json.dumps(ref))
    o = next(x for x in d1(other)["requests"] if x["id"] == PROMPT)
    for pos in DELTA_POSITIONS:
        tok = str(r["prompt_token_ids"][pos])
        o["prompt_logprobs"][pos][tok][0] -= 0.001
    for pos, (top_r, top_o, verdict) in FLIPS.items():
        tok = str(r["prompt_token_ids"][pos])
        tight = verdict == "inconclusive"
        r["prompt_logprobs"][pos] = top_dict(tok, -3.0, 9, top_r, tight)
        o["prompt_logprobs"][pos] = top_dict(tok, -3.001, 9, top_o, tight)
    ref_path.write_text(json.dumps(ref))
    for name, client in (("direct-op", ref), ("direct-on", other)):
        path = root / name / "client.json"
        mine = json.loads(path.read_text())
        theirs = {s["name"]: s for s in client["sets"]}
        for s in mine["sets"]:  # keep timings (steps), replace outputs
            by_id = {x["id"]: x for x in theirs[s["name"]]["requests"]}
            for x in s["requests"]:
                if "prompt_logprobs" in x:
                    x["prompt_logprobs"] = by_id[x["id"]]["prompt_logprobs"]
        path.write_text(json.dumps(mine))


def run(*args) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(TOOL), *map(str, args)],
        capture_output=True,
        text=True,
    )


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="e1-chunk-breakdown-regression-"))
    (work / "eager").mkdir()
    rp.write_datasets(work / "eager")
    eager = rp.build_clean_result(work / "eager")
    import run_compiled_regression as rc  # patches rp for compiled sessions

    (work / "compiled").mkdir()
    rc.rp.write_datasets(work / "compiled")
    root = rc.rp.build_clean_result(work / "compiled")
    inject(root)
    digests = (tree_digest(root), tree_digest(eager))
    out = work / "out"
    res = run(
        "--result", root, "--eager-result", eager, "--output-dir", out, "--limit", 0.125
    )
    check("exit_0", res.returncode == 0, res.stderr[-400:] or res.stdout[-400:])
    check("results_unchanged", (tree_digest(root), tree_digest(eager)) == digests)
    for target in (root / "x", eager / "x"):
        r = run("--result", root, "--eager-result", eager, "--output-dir", target)
        check(
            f"refuses_output_inside_{target.parent.name}",
            r.returncode == 2 and not target.exists(),
        )
    if res.returncode:
        print(f"FAILED: {len(FAILURES)} failure(s); work dir {work}")
        return 1
    d = json.loads((out / "breakdown.json").read_text())
    b = d["compiled"]["direct-off vs direct-on"]
    want_nonzero = len(DELTA_POSITIONS) + len(FLIPS)
    check(
        "totals_exact",
        b["totals"]["nonzero"] == want_nonzero and b["totals"]["flips"] == len(FLIPS),
        b["totals"],
    )
    nonzero_cells = [
        (c["id"], c["chunk"], c["chunk_size"], c["nonzero"])
        for c in b["cells"]
        if c["nonzero"]
    ]
    check(
        "only_second_chunk_of_4097",
        nonzero_cells == [(PROMPT, 1, 2048, want_nonzero)],
        nonzero_cells,
    )
    first = next(c for c in b["cells"] if c["id"] == PROMPT and c["chunk"] == 0)
    check(
        "first_chunk_zero_with_size",
        first["nonzero"] == 0
        and first["chunk_size"] == 2049
        and first["positions"] == 2049,
        first,
    )
    loc = b["nonzero"][0]["location"]
    check(
        "positions_absolute_and_relative",
        b["nonzero"][0]["row"] == 2049
        and loc["chunk_start_row"] == 2049
        and loc["row_in_chunk"] == 0
        and loc["relative_in_chunk"] == 0.0,
        loc,
    )
    cell = next(c for c in b["cells"] if c["id"] == PROMPT and c["chunk"] == 1)
    check(
        "row_quantiles",
        cell["nonzero_row_in_chunk_quantiles"][0] == 0
        and cell["nonzero_row_in_chunk_quantiles"][-1] == 3003 - 2049,
        cell["nonzero_row_in_chunk_quantiles"],
    )
    got = {f["pos"]: f["verdict"] for f in b["flips"]}
    check("flip_verdicts", got == {p: v[2] for p, v in FLIPS.items()}, got)
    bound = {f["pos"]: f["gap_ref_lower_bound"] for f in b["flips"]}
    check(
        "lower_bounds",
        abs(bound[3003] - 0.6) < 1e-9
        and abs(bound[3004] - 0.08) < 1e-9
        and bound[3000] is None,
        bound,
    )
    check(
        "op_vs_off_identical",
        d["compiled"]["direct-off vs direct-op"]["totals"]["nonzero"] == 0,
    )
    e = d["eager"]
    sizes = [(c["chunk"], c["chunk_size"]) for c in e["cells"] if c["id"] == PROMPT]
    # Row 4096 (the 1-row fixed remainder) predicts no prompt token, so only
    # the 4096-row chunk has compared positions.
    check("eager_fixed_chunks", sizes == [(0, 4096)], sizes)
    check("mode_comparison_present", PROMPT in d["mode_comparison"])
    report = (out / "report.md").read_text()
    check(
        "report_caveats",
        "hypotheses, not findings" in report
        and "cannot be attributed to the policy alone" in report
        and "not excluded" in report,
    )

    no_limit = run("--result", root, "--output-dir", work / "nolimit")
    nd = json.loads((work / "nolimit/breakdown.json").read_text())
    verdicts = nd["compiled"]["direct-off vs direct-on"]["totals"]["flips_by_verdict"]
    check(
        "no_limit_not_classified",
        no_limit.returncode == 0
        and nd["limit_source"] == "none"
        and verdicts == {"limit_unavailable": len(FLIPS)},
        verdicts,
    )
    (root / "analysis.json").write_text(
        json.dumps(
            {
                "gates": [
                    {"name": "prompt_logprobs:top1_flips_are_near_ties", "limit": 0.5}
                ]
            }
        )
    )
    from_file = run("--result", root, "--output-dir", work / "fromfile")
    fd = json.loads((work / "fromfile/breakdown.json").read_text())
    check(
        "limit_from_analysis",
        from_file.returncode == 0
        and fd["limit"] == 0.5
        and fd["compiled"]["direct-off vs direct-on"]["totals"]["flips_by_verdict"]
        == {"within_limit": 3, "confirmed_violation": 1, "inconclusive": 1},
        fd["limit_source"],
    )
    missing = work / "missing"
    missing.mkdir()
    check(
        "missing_sessions_exit_2",
        run("--result", missing, "--output-dir", work / "m").returncode == 2,
    )
    print(
        f"{'FAILED' if FAILURES else 'PASSED'}: {len(FAILURES)} failure(s); "
        f"work dir {work}"
    )
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
