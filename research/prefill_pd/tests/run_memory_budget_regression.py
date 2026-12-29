# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Local regression test of analyze_memory_budget.py on synthetic results.

Checks healthy pairs, an OOM startup, a value missing from the log (reported
as unavailable, never zero), a budget skipped by the pre-run check and a
missing run directory (exit status 1):

    python -I research/prefill_pd/tests/run_memory_budget_regression.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ANALYZER = Path(__file__).resolve().parents[1] / "analysis/analyze_memory_budget.py"
PROFILE = (
    "DEBUG Memory profiling takes 3.10 seconds. Total non KV cache memory: "
    "{non}GiB; torch peak memory increase: {peak}GiB; total consumed (from "
    "mem_get_info): 16.20GiB; weights memory: 14.99GiB.\n"
)


def write_run(root: Path, budget: int, arm: str, outcome: str, log: str) -> None:
    d = root / f"b{budget}-{arm}"
    d.mkdir()
    (d / "outcome.json").write_text(
        json.dumps(
            {
                "outcome": outcome,
                "budget": budget,
                "arm": arm,
                "chunk": 0,
                "seconds": 60,
            }
        )
    )
    (d / "prefill.log").write_text(log)
    (d / "gpu.csv").write_text("t, 30000\nt, 33000\n")


def healthy_log(peak: float, kv_gib: float, tokens: str, profile=True) -> str:
    text = PROFILE.format(non=16.2 + peak, peak=peak) if profile else ""
    return text + (
        f"INFO Available KV cache memory: {kv_gib} GiB\n"
        f"INFO GPU KV cache size: {tokens} tokens, Maximum concurrency 2.0x\n"
    )


def build(root: Path, drop_run: bool) -> None:
    budgets = [
        {"budget": 8192, "feasible": True, "reasons": []},
        {"budget": 65536, "feasible": True, "reasons": []},
        {"budget": 131072, "feasible": False, "reasons": ["too large"]},
    ]
    (root / "precheck.json").write_text(json.dumps({"budgets": budgets}))
    write_run(root, 8192, "off", "healthy", healthy_log(1.40, 16.00, "131,072"))
    write_run(root, 8192, "on", "healthy", healthy_log(0.85, 16.55, "135,584"))
    write_run(
        root,
        65536,
        "off",
        "exited",
        "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate\n",
    )
    if not drop_run:
        write_run(
            root,
            65536,
            "on",
            "healthy",
            healthy_log(0.0, 12.0, "98,304", profile=False),
        )


def run(root: Path) -> tuple[int, dict]:
    proc = subprocess.run(
        [sys.executable, "-I", str(ANALYZER), str(root)], capture_output=True, text=True
    )
    return proc.returncode, json.loads((root / "memory-budget.json").read_text())


def main() -> int:
    failures = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name} {detail}")
        if not ok:
            failures.append(name)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "clean"
        root.mkdir()
        build(root, drop_run=False)
        code, result = run(root)
        rows = {r["budget"]: r for r in result["budgets"]}
        b8 = rows[8192]
        check("exit_zero_when_all_classified", code == 0, result["problems"])
        check(
            "activation_peak_reduction",
            abs(b8["activation_peak_reduction"] - (1 - 0.85 / 1.40)) < 1e-9,
        )
        check(
            "kv_tokens_difference",
            b8["on_minus_off"]["gpu_kv_cache_tokens"] == 135584 - 131072,
        )
        r65 = rows[65536]["runs"]
        check("oom_classified", r65["off"]["oom"] and r65["off"]["classified"])
        check(
            "missing_value_is_null_not_zero",
            r65["on"]["torch_peak_increase_gib"] is None
            and rows[65536]["on_minus_off"]["torch_peak_increase_gib"] is None
            and rows[65536]["activation_peak_reduction"] is None,
        )
        check("skipped_budget_reported", rows[131072]["outcome"] == "skipped_precheck")
        md = (root / "memory-budget.md").read_text()
        check("table_marks_unavailable", "n/a" in md and "| 65536 | on |" in md)
        missing = Path(tmp) / "missing"
        missing.mkdir()
        build(missing, drop_run=True)
        code, result = run(missing)
        check(
            "missing_run_fails_closed",
            code == 1 and result["problems"],
            result["problems"],
        )
    print(f"{'FAILED' if failures else 'PASSED'}: {len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
