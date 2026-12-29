# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize one e1-memory-budget result directory (exploratory, startup only).

For each token budget and arm (E1-off, E1-on with the existing eager 4096-row
chunks) reports the outcome (healthy, exited, startup timeout, OOM, or skipped
by the pre-run compatibility check), vLLM's profiled activation peak (torch
peak memory increase), non-KV memory, available KV cache memory, KV token
capacity, the nvidia-smi peak, and the E1-on minus E1-off differences. A value
that was not logged is reported as unavailable (null), never as zero. Writes
``memory-budget.json``, ``memory-budget.csv`` and ``memory-budget.md``.

Exit status: 0 when every feasible run produced a result (healthy, or a
classified startup failure such as OOM); 1 when a run is missing or its outcome
is unclassified. These are single startup measurements per cell: they show
whether chunking changes memory at larger budgets, not compiled performance.
"""

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import regex as re

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("pilot", HERE / "analyze_e1_pilot.py")
PILOT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PILOT)

ARMS = ("off", "on")
OOM = re.compile(
    r"CUDA out of memory|OutOfMemoryError|No available memory for the cache blocks|"
    r"larger than the available KV cache memory|insufficient.*memory",
    re.I,
)
FIELDS = (
    "torch_peak_increase_gib",
    "non_kv_cache_gib",
    "available_kv_cache_gib",
    "gpu_kv_cache_tokens",
    "nvidia_smi_peak_mib",
)


def run_result(d: Path) -> dict:
    out = {"present": d.exists()}
    if not d.exists():
        return out
    outcome = json.loads((d / "outcome.json").read_text())
    log = (
        (d / "prefill.log").read_text(errors="replace")
        if (d / "prefill.log").exists()
        else ""
    )
    out.update(outcome)
    out.update(PILOT.startup_memory(log))
    peak = None
    gpu = d / "gpu.csv"
    if gpu.exists():
        for line in gpu.read_text().splitlines():
            field = line.rsplit(",", 1)[-1].strip()
            if field.isdigit():
                peak = max(peak or 0, int(field))
    out["nvidia_smi_peak_mib"] = peak
    match = OOM.search(log)
    out["oom"] = bool(match)
    out["failure_line"] = match.group(0) if match else None
    if out["outcome"] != "healthy":
        out["classified"] = out["oom"] or out["outcome"] == "startup_timeout"
    else:
        out["classified"] = True
    return out


def diff(on, off):
    if on is None or off is None:
        return None
    return on - off


def analyze(root: Path) -> dict:
    precheck = json.loads((root / "precheck.json").read_text())
    rows, problems = [], []
    for b in precheck["budgets"]:
        budget = b["budget"]
        row = {"budget": budget, "feasible": b["feasible"], "reasons": b["reasons"]}
        if not b["feasible"]:
            row["outcome"] = "skipped_precheck"
            rows.append(row)
            continue
        runs = {arm: run_result(root / f"b{budget}-{arm}") for arm in ARMS}
        for arm, r in runs.items():
            if not r["present"]:
                problems.append(f"budget {budget} {arm}: no run directory")
            elif not r["classified"]:
                problems.append(f"budget {budget} {arm}: unclassified {r['outcome']}")
        row["runs"] = runs
        row["on_minus_off"] = {
            f: diff(runs["on"].get(f), runs["off"].get(f)) for f in FIELDS
        }
        off_peak = runs["off"].get("torch_peak_increase_gib")
        on_peak = runs["on"].get("torch_peak_increase_gib")
        row["activation_peak_reduction"] = (
            1 - on_peak / off_peak if on_peak is not None and off_peak else None
        )
        rows.append(row)
    return {"budgets": rows, "problems": problems, "precheck": precheck}


def write_tables(root: Path, result: dict) -> None:
    header = ["budget", "arm", "outcome", "oom", *FIELDS]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    with (root / "memory-budget.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in result["budgets"]:
            for arm in ARMS:
                r = row.get("runs", {}).get(arm, {})
                values = [
                    row["budget"],
                    arm,
                    r.get("outcome", row.get("outcome")),
                    r.get("oom"),
                    *(r.get(k) for k in FIELDS),
                ]
                w.writerow(["" if v is None else v for v in values])
                lines.append(
                    "| "
                    + " | ".join("n/a" if v is None else str(v) for v in values)
                    + " |"
                )
    notes = [
        "",
        "Exploratory startup measurements of the eager E1 (fixed 4096-row chunks),",
        "one run per cell. n/a means not logged (not zero). The official benchmark",
        "budget stays 8192; these numbers do not predict compiled performance.",
    ]
    (root / "memory-budget.md").write_text("\n".join(lines + notes) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    root = parser.parse_args().result_dir
    result = analyze(root)
    (root / "memory-budget.json").write_text(json.dumps(result, indent=2))
    write_tables(root, result)
    print(json.dumps({"problems": result["problems"]}, indent=2))
    sys.exit(1 if result["problems"] else 0)


if __name__ == "__main__":
    main()
