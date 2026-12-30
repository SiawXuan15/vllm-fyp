# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU checks for the caching-allocator memory model and its reanalysis.

    PYTHONPATH=$E1_REPO python research/prefill_pd/tests/run_alloc_model_regression.py

Covers each allocator rule at its boundaries, the nine sizes measured in NSCC
job 26642143, a sweep of other sizes against an independent closed-form
oracle and invariants, the read-only reanalysis of a result.json, and the
validator's allocator-aware memory gates.
"""

import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
REANALYZE = ROOT / "analysis" / "reanalyze_op_memory.py"
FAILURES: list[str] = []
MIB = 1 << 20
H, INTER, C = 4096, 14336, 4096


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


alloc = load("e1_alloc_model", SCRIPTS / "e1_alloc_model.py")
MLP = load("e1_mlp", SCRIPTS / "validate-e1-mlp.py")


def check(name: str, ok: bool, detail="") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}{f': {detail}' if detail else ''}")
    if not ok:
        FAILURES.append(name)


def one_block(nbytes: int, expandable: bool = False) -> int:
    a = alloc.CachingAllocator(expandable_segments=expandable)
    return a.malloc(nbytes).size


def check_rules() -> None:
    """Each rule of PyTorch 2.14.0's allocator, derived by hand."""
    check("rule:round_512", (alloc.round_size(1), alloc.round_size(513)) == (512, 1024))
    check(
        "rule:segment_sizes",
        [
            alloc.segment_size(s)
            for s in (MIB, MIB + 512, 10 * MIB - 512, 10 * MIB, 10 * MIB + 512)
        ]
        == [2 * MIB, 20 * MIB, 20 * MIB, 10 * MIB, 12 * MIB],
    )
    # 63 MiB in a 64 MiB segment leaves exactly 1 MiB: not split (> 1 MiB needed).
    check("rule:large_leftover_exactly_1mib_not_split", one_block(63 * MIB) == 64 * MIB)
    check(
        "rule:large_leftover_above_1mib_split",
        one_block(63 * MIB - 512) == 63 * MIB - 512,
    )
    check("rule:small_pool_split_at_512", one_block(MIB) == MIB)
    check("rule:mid_size_uses_20mib_segment_split", one_block(5 * MIB) == 5 * MIB)
    check("rule:expandable_segments_no_slack", one_block(63 * MIB, True) == 63 * MIB)
    a = alloc.CachingAllocator()
    big = a.malloc(100 * MIB)
    a.free(big)
    reused = a.malloc(99 * MIB + 512)  # 100 MiB free block, leftover < 1 MiB
    check(
        "rule:reused_block_not_split_when_leftover_small",
        reused.size == 100 * MIB and a.segments == 1,
    )
    a.free(reused)
    part = a.malloc(50 * MIB)
    check(
        "rule:reused_block_split_and_merged_on_free",
        part.size == 50 * MIB
        and a.segments == 1
        and sorted(b.size for b in a.blocks) == [50 * MIB, 50 * MIB],
    )
    a.free(part)
    check("rule:free_merges_segment", [b.size for b in a.blocks] == [100 * MIB])
    a = alloc.CachingAllocator()
    a.seed_free_block(80 * MIB, False)
    check("rule:seeded_free_block_is_reused", a.malloc(79 * MIB + 512).size == 80 * MIB)


OBSERVED = {  # NSCC job 26642143, eager opc; the five passing equalled the formula
    4095: 352321536,
    4608: 236978176,
    8193: 302706688,
    8209: 303009792,
}


def formula(n: int, chunk: int = C) -> dict:
    largest = max(e - s for s, e in alloc.balanced_bounds(n, chunk))
    return MLP.predicted_peaks(n, H, INTER, largest)["allocator_rounded"]


def model(n: int, bounds=None, expandable=False) -> dict:
    bounds = alloc.balanced_bounds(n, C) if bounds is None else bounds
    return alloc.predict_peak(n, H, INTER, bounds, expandable_segments=expandable)


def check_observed() -> None:
    sizes = (1, 128, 4095, 4096, 4097, 4608, 8192, 8193, 8209)
    got = {n: model(n)["peak"] for n in sizes}
    want = {n: OBSERVED.get(n, formula(n)["chunked"]) for n in sizes}
    check(
        "observed:nine_sizes_reproduced_exactly",
        got == want,
        {n: (got[n], want[n]) for n in sizes if got[n] != want[n]},
    )
    fails = [n for n in sizes if formula(n)["chunked"] != want[n]]
    check(
        "observed:formula_fails_exactly_the_reported_four",
        fails == sorted(OBSERVED),
        fails,
    )


def block(r: int) -> int:
    """Independent: the block a fresh request gets under the default rules."""
    r = alloc.round_size(r)
    seg = alloc.segment_size(r)
    return seg if r > MIB and seg - r <= MIB else r


ORACLE_MIN_ROWS = 366  # n * INTER * 2 bytes >= 10 MiB: every MLP tensor is large


def oracle(n: int, first_chunk: int | None) -> int:
    """Closed form for n >= ORACLE_MIN_ROWS, written separately from the model.

    Fresh gate_up and act take their own segments (their leftovers, < 2 MiB,
    can fit nothing later); down reuses gate_up's freed segment, so the peak
    is gate_up + act. Chunked: the output first, then the largest (first)
    chunk on fresh segments; later, smaller chunks reuse those segments and
    cannot exceed it.
    """
    k = n if first_chunk is None else first_chunk
    peak = block(k * 2 * INTER * 2) + block(k * INTER * 2)
    return peak if first_chunk is None else block(n * H * 2) + peak


def check_sweep() -> None:
    sizes = list(range(1, 12300))
    ref_bad, inv_bad, exp_bad, grid_bad = [], [], [], []
    for n in sizes:
        theory = formula(n)
        ref = model(n, [(0, n)])
        opc = model(n)
        if n >= ORACLE_MIN_ROWS:
            bal = alloc.balanced_bounds(n, C)
            first = None if len(bal) == 1 else bal[0][1] - bal[0][0]
            fixed = model(n, alloc.fixed_bounds(n, C))
            if (
                ref["peak"] != oracle(n, None)
                or opc["peak"] != oracle(n, first)
                or fixed["peak"] != oracle(n, None if n <= C else C)
            ):
                ref_bad.append(n)
        slack = opc["peak"] - theory["chunked"]
        if not 0 <= slack <= opc["split_slack_bound"] or slack != opc["slack_at_peak"]:
            inv_bad.append(n)
        if model(n, expandable=True)["peak"] != theory["chunked"]:
            exp_bad.append(n)
        chunks = [e - s for s, e in alloc.balanced_bounds(n, C)]
        # 512 rows: every MLP tensor (28672, 57344, 8192 B per row) is a
        # multiple of 2 MiB, so no segment has a leftover.
        if n % 512 == 0 and all(k % 512 == 0 for k in chunks) and slack:
            grid_bad.append(n)
    check(
        "sweep:reference_balanced_fixed_match_independent_oracle",
        not ref_bad,
        ref_bad[:5],
    )
    check("sweep:slack_nonnegative_within_split_bound", not inv_bad, inv_bad[:5])
    check("sweep:expandable_segments_equals_formula", not exp_bad, exp_bad[:5])
    check("sweep:2mib_aligned_rows_have_no_slack", not grid_bad, grid_bad[:5])
    with_slack = [n for n in sizes if model(n)["peak"] != formula(n)["chunked"]]
    check(
        "sweep:slack_occurs_at_some_sizes_only",
        0 < len(with_slack) < len(sizes),
        f"{len(with_slack)}/{len(sizes)}",
    )
    # Boundary rows: activation leftover exactly 1 MiB vs just over.
    exact = [
        n
        for n in sizes
        if alloc.segment_size(n * INTER * 2) - n * INTER * 2 == MIB
        and n * INTER * 2 >= 10 * MIB
    ]
    check(
        "sweep:exact_1mib_leftover_rows_carry_1mib_slack",
        bool(exact) and all(model(n, [(0, n)])["slack_at_peak"] >= MIB for n in exact),
        exact[:5],
    )
    fixed = model(4095, alloc.fixed_bounds(4095, C))
    check(
        "sweep:fixed_equals_balanced_when_unchunked",
        fixed["peak"] == model(4095)["peak"],
    )


ORIGINAL_FAILURES = [
    "4095/memory:eager_opc_matches_balanced_prediction",
    "4095/memory:eager_opc_not_above_fixed_chunk_prediction",
    "4608/memory:eager_opc_matches_balanced_prediction",
    "8193/memory:eager_opc_matches_balanced_prediction",
    "8209/memory:eager_opc_matches_balanced_prediction",
]


def synthetic_result() -> dict:
    """result.json as validate-e1-op.py (commit 2f7d04c0) wrote it."""
    cases = {}
    for n in (1, 128, 4095, 4096, 4097, 4608, 8192, 8193, 8209):
        largest = max(e - s for s, e in alloc.balanced_bounds(n, C))
        bal = MLP.predicted_peaks(n, H, INTER, largest)
        fix = MLP.predicted_peaks(n, H, INTER, C)
        opc = OBSERVED.get(n, bal["allocator_rounded"]["chunked"])
        ref = model(n, [(0, n)])["peak"]
        measured = dict(
            eager_reference=ref,
            eager_opc=opc,
            compiled_reference=ref + 4096,
            compiled_op0=ref + 4096,
            compiled_opc=opc,
        )
        gates = {
            "memory:eager_opc_matches_balanced_prediction": {
                "passed": opc == bal["allocator_rounded"]["chunked"]
            },
            "memory:eager_opc_not_above_fixed_chunk_prediction": {
                "passed": opc <= fix["allocator_rounded"]["chunked"]
            },
        }
        if n > C:
            gates["memory:compiled_opc_below_compiled_op0"] = {"passed": True}
        cases[str(n)] = {
            "status": "completed",
            "gates": gates,
            "memory": {
                "measured": measured,
                "predicted_balanced": bal,
                "predicted_fixed_chunk": fix,
                "largest_chunk": largest,
            },
        }
    return {
        "processes": {
            "64/128/16": {"torch_version": "2.14.0+cu126"},
            "4096/14336/4096": {"torch_version": "2.14.0+cu126"},
        },
        "all_failures": [f"4096/14336/4096/{f}" for f in ORIGINAL_FAILURES],
        "failures_by_category": {
            "memory": [f"4096/14336/4096/{f}" for f in ORIGINAL_FAILURES]
        },
        "shapes": {
            "64/128/16": {"cases": {"1": {"gates": {}}}},
            "4096/14336/4096": {"cases": cases},
        },
    }


def reanalyze(data: dict, tmp: Path, name: str, out=None):
    src = tmp / name / "result.json"
    src.parent.mkdir()
    src.write_text(json.dumps(data))
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    out = out or tmp / f"{name}-out"
    run = subprocess.run(
        [
            sys.executable,
            "-I",
            str(REANALYZE),
            "--result",
            str(src),
            "--output-dir",
            str(out),
        ],
        capture_output=True,
        text=True,
    )
    unchanged = hashlib.sha256(src.read_bytes()).hexdigest() == digest
    report = (
        json.loads((out / "reanalysis.json").read_text())
        if (out / "reanalysis.json").exists()
        else None
    )
    return run.returncode, report, unchanged, out, run.stderr


def check_reanalysis() -> None:
    base = synthetic_result()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        code, rep, unchanged, out, err = reanalyze(base, tmp, "clean")
        s = (rep or {}).get("summary", {})
        check(
            "reanalysis:clean_passes_retrospective",
            code == 0
            and s.get("retrospective_status") == "passed"
            and not s.get("retrospective_failures"),
            (code, err[-300:]),
        )
        check(
            "reanalysis:original_five_failures_preserved",
            sorted(f.rsplit("/", 2)[-2] for f in s.get("original_memory_failures", []))
            == sorted(["4095", "4095", "4608", "8193", "8209"]),
            s.get("original_memory_failures"),
        )
        md = (out / "report.md").read_text() if (out / "report.md").exists() else ""
        check(
            "reanalysis:original_job_failure_preserved_and_headlined",
            s.get("original_job_status") == "failed"
            and s.get("original_job_exit_status") == 1
            and rep["original_job"]["failure_count"] == 5
            and rep["original_job"]["failures"]
            == [f"4096/14336/4096/{f}" for f in ORIGINAL_FAILURES]
            and md.splitlines()[2].startswith("**Original GPU job: FAILED**")
            and md.index("Original GPU job") < md.index("Retrospective"),
        )
        check(
            "reanalysis:verified_separate_from_assumed",
            rep["verified"]
            and rep["assumptions"]
            and "Verified:" in md
            and "Assumed about the original NSCC environment (not verified):" in md,
        )
        check(
            "reanalysis:input_unchanged_and_outputs_written",
            unchanged
            and rep["input"]["unchanged"]
            and all(
                (out / f).exists()
                for f in ("report.md", "memory_cases.csv", "memory_savings.csv")
            ),
        )
        c4608 = next(c for c in rep["cases"] if c["n"] == 4608)
        check(
            "reanalysis:measured_and_theoretical_savings_separate",
            set(c4608["measured_savings"])
            >= {"eager_opc_vs_reference", "compiled_opc_vs_op0"}
            and "balanced_vs_reference" in c4608["theoretical_savings"]
            and "eager_opc_vs_reference" not in c4608["theoretical_savings"],
        )
        check(
            "reanalysis:expandable_segments_excluded_by_measurements",
            rep["config_evidence"]["consistent"]
            == {"default": True, "expandable_segments": False},
        )
        code, _, _, _, err = reanalyze(base, tmp, "inside", out=tmp / "inside" / "x")
        check(
            "reanalysis:refuses_output_inside_input_dir", code == 2 and "REFUSED" in err
        )
        code, _, _, _, err = reanalyze(base, tmp, "exists", out=tmp / "clean-out")
        check("reanalysis:refuses_existing_output_dir", code == 2 and "REFUSED" in err)
        bad = copy.deepcopy(base)
        bad["shapes"]["4096/14336/4096"]["cases"]["8193"]["memory"]["measured"][
            "eager_opc"
        ] += 512
        code, rep, *_ = reanalyze(bad, tmp, "off-by-512")
        check(
            "reanalysis:off_by_one_block_fails",
            code == 1
            and any("8193" in f for f in rep["summary"]["retrospective_failures"]),
        )
        bad = copy.deepcopy(base)
        del bad["shapes"]["4096/14336/4096"]["cases"]["4608"]["memory"]["measured"][
            "eager_reference"
        ]
        code, rep, *_ = reanalyze(bad, tmp, "missing")
        check(
            "reanalysis:missing_measurement_inconclusive_not_pass",
            code == 2 and rep["summary"]["retrospective_status"] == "inconclusive",
        )
        bad = copy.deepcopy(base)
        bad["shapes"]["4096/14336/4096"]["cases"]["4097"]["memory"][
            "predicted_balanced"
        ]["allocator_rounded"]["chunked"] += 1
        code, rep, *_ = reanalyze(bad, tmp, "formula-mismatch")
        check(
            "reanalysis:recorded_formula_mismatch_inconclusive",
            code == 2 and rep["summary"]["retrospective_status"] == "inconclusive",
        )
        bad = copy.deepcopy(base)
        del bad["shapes"]["4096/14336/4096"]
        code, rep, *_ = reanalyze(bad, tmp, "no-memory")
        check("reanalysis:no_memory_results_inconclusive", code == 2)


def check_validator_gates() -> None:
    """The validator's memory gates, with measurements stubbed on CPU."""
    import types

    v = load("validator", SCRIPTS / "validate-e1-op.py")
    default = {"env": {}, "backend": "native", "default": True}

    def run(n, peaks, config=default):
        v.peak_bytes = lambda fn, x: {"peak": peaks[fn], "free_cached_blocks": []}
        v.allocator_config = lambda: config
        rec = {"gates": {}, "failures": []}
        x = types.SimpleNamespace(shape=(n, H))
        v.memory_phase(
            rec, ("ref", "op0e", "opc"), ("cref", "cop0", "copc"), x, H, INTER, C
        )
        return rec

    def peaks(n, opc):
        ref = model(n, [(0, n)])["peak"]
        return {"ref": ref, "opc": opc, "cref": ref, "cop0": ref, "copc": opc}

    rec = run(8193, peaks(8193, OBSERVED[8193]))
    check(
        "validator:observed_slack_passes_allocator_gates",
        not rec["failures"],
        rec["failures"],
    )
    rec = run(8193, peaks(8193, formula(8193)["chunked"]))
    check(
        "validator:formula_value_fails_allocator_model_gate",
        rec["failures"] == ["memory:eager_opc_matches_allocator_model"],
        rec["failures"],
    )
    rec = run(
        8193,
        peaks(8193, OBSERVED[8193]),
        {
            "env": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            "backend": "native",
            "default": False,
        },
    )
    check(
        "validator:non_default_allocator_config_fails",
        "memory:allocator_config_default" in rec["failures"],
    )
    mem = run(4608, peaks(4608, OBSERVED[4608]))
    m = mem.get("memory", {})
    check(
        "validator:theoretical_formula_kept_and_reported",
        m.get("predicted_balanced") == MLP.predicted_peaks(4608, H, INTER, 2304)
        and m["theoretical_slack"]["eager_opc"] == MIB
        and "measured_savings" in m
        and "theoretical_savings" in m,
    )


def main() -> None:
    check_rules()
    check_observed()
    check_sweep()
    check_reanalysis()
    check_validator_gates()
    print(f"{'FAILED' if FAILURES else 'PASSED'}: {len(FAILURES)} failure(s)")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
