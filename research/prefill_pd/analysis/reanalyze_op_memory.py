# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only, CPU-only re-gating of validate-e1-op.py memory results.

The original memory gates of a result.json compare measured peaks with the
theoretical formula of validate-e1-mlp.py, which models only 512-byte rounding.
This script keeps those gates and their outcomes verbatim, and adds
retrospective gates against the caching-allocator model (e1_alloc_model.py)
using only the measured values already recorded; no GPU is used.

    python reanalyze_op_memory.py --result RESULT.json --output-dir NEW_DIR

The input is never written (its SHA-256 is checked before and after) and
NEW_DIR must be new and outside the input's directory. Exit 0: every
retrospective gate passes; 1: a retrospective gate fails; 2: missing or
inconsistent input (reported as unavailable, never as a pass).
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


MLP = _load("e1_mlp", "validate-e1-mlp.py")
alloc = _load("e1_alloc_model", "e1_alloc_model.py")

MEASURED_KEYS = (
    "eager_reference",
    "eager_opc",
    "compiled_reference",
    "compiled_op0",
    "compiled_opc",
)
# Candidate allocator settings, to see which the measurements are consistent
# with (roundup_power2_divisions and max_split_size are not modelled).
CONFIGS = {"default": False, "expandable_segments": True}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate(gates: dict, name: str, passed: bool, **detail) -> None:
    gates[name] = {"passed": bool(passed), **detail}


def analyze_case(n: int, case: dict, hidden: int, inter: int, chunk: int) -> dict:
    out = {"n": n, "status": case.get("status"), "problems": []}
    out["original_gates"] = {
        k: v for k, v in case.get("gates", {}).items() if k.startswith("memory:")
    }
    memory = case.get("memory")
    measured = (memory or {}).get("measured") or {}
    missing = [k for k in MEASURED_KEYS if not isinstance(measured.get(k), int)]
    if missing:
        out["problems"].append(f"measured values unavailable: {missing}")
        out["measured"] = {k: measured.get(k) for k in MEASURED_KEYS}
        return out
    out["measured"] = measured

    bounds = alloc.balanced_bounds(n, chunk)
    largest = max(e - s for s, e in bounds)
    balanced = MLP.predicted_peaks(n, hidden, inter, largest)
    fixed = MLP.predicted_peaks(n, hidden, inter, chunk)
    if (balanced, fixed) != (
        memory.get("predicted_balanced"),
        memory.get("predicted_fixed_chunk"),
    ):
        out["problems"].append("recorded theoretical predictions not reproduced")
    theory = balanced["allocator_rounded"]
    out["theoretical"] = {
        "reference": theory["reference"],
        "balanced_chunked": theory["chunked"],
        "fixed_chunked": fixed["allocator_rounded"]["chunked"],
        "unrounded_reference": balanced["unrounded"]["reference"],
        "unrounded_balanced_chunked": balanced["unrounded"]["chunked"],
    }

    models = {}
    for label, expandable in CONFIGS.items():
        models[label] = {
            "eager_reference": alloc.predict_peak(
                n, hidden, inter, [(0, n)], expandable_segments=expandable
            ),
            "eager_opc": alloc.predict_peak(
                n, hidden, inter, bounds, expandable_segments=expandable
            ),
            "eager_fixed_chunk": alloc.predict_peak(
                n,
                hidden,
                inter,
                alloc.fixed_bounds(n, chunk),
                expandable_segments=expandable,
            ),
        }
    model = models["default"]
    out["allocator_model"] = {k: v["peak"] for k, v in model.items()}
    out["allocator_model_live_at_peak"] = model["eager_opc"]["live_at_peak"]
    out["config_consistency"] = {
        label: {
            k: measured[k] == m[k]["peak"] for k in ("eager_reference", "eager_opc")
        }
        for label, m in models.items()
    }
    slack = measured["eager_opc"] - theory["chunked"]
    out["slack_vs_theoretical"] = {
        "eager_opc": slack,
        "eager_reference": measured["eager_reference"] - theory["reference"],
        "model_slack_eager_opc": model["eager_opc"]["slack_at_peak"],
        "split_slack_bound": model["eager_opc"]["split_slack_bound"],
    }

    retro = {}
    for key in ("eager_reference", "eager_opc"):
        gate(
            retro,
            f"retro:{key}_matches_allocator_model",
            measured[key] == model[key]["peak"],
            measured=measured[key],
            predicted=model[key]["peak"],
        )
    gate(
        retro,
        "retro:eager_opc_slack_within_split_bound",
        0 <= slack <= model["eager_opc"]["split_slack_bound"],
        slack=slack,
        bound=model["eager_opc"]["split_slack_bound"],
    )
    gate(
        retro,
        "retro:eager_opc_not_above_fixed_chunk_allocator_model",
        measured["eager_opc"] <= model["eager_fixed_chunk"]["peak"],
        measured=measured["eager_opc"],
        fixed=model["eager_fixed_chunk"]["peak"],
    )
    out["retrospective_gates"] = retro

    out["measured_savings"] = {
        "eager_opc_vs_reference": 1
        - measured["eager_opc"] / measured["eager_reference"],
        "compiled_opc_vs_reference": 1
        - measured["compiled_opc"] / measured["compiled_reference"],
        "compiled_opc_vs_op0": 1 - measured["compiled_opc"] / measured["compiled_op0"],
        "compiled_opc_equals_eager_opc": measured["compiled_opc"]
        == measured["eager_opc"],
    }
    out["theoretical_savings"] = {
        "balanced_vs_reference": 1 - theory["chunked"] / theory["reference"],
        "allocator_model_vs_reference": 1
        - model["eager_opc"]["peak"] / model["eager_reference"]["peak"],
    }
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt(v) -> str:
    return f"{v:.4%}" if isinstance(v, float) else str(v)


def report_md(data: dict) -> str:
    lines = [
        "# E1 op memory reanalysis (retrospective, CPU-only)",
        "",
        f"**Original GPU job: {data['original_job']['status'].upper()}** (exit "
        f"status {data['original_job']['exit_status']}, "
        f"{data['original_job']['failure_count']} failed gates; "
        f"{data['original_job']['exit_status_source']}). This reanalysis does "
        "not change that outcome.",
        "",
        f"**Retrospective allocator-aware memory gates: "
        f"{data['summary']['retrospective_status'].upper()}**, computed on CPU "
        "from the measured values the job recorded; no GPU was rerun.",
        "",
        f"Input: `{data['input']['path']}` (SHA-256 `{data['input']['sha256']}`, "
        f"unchanged: {data['input']['unchanged']}).",
        f"Allocator model: PyTorch {alloc.TORCH_VERSION} (`{alloc.TORCH_COMMIT}`), "
        "default settings; recorded run versions: "
        f"{data['recorded_torch_versions']}.",
        "",
        "Original gates are copied verbatim from the input; retrospective gates "
        "(`retro:*`) are new and use the same measured values. Measured savings "
        "are ratios of measured peaks; theoretical values are predictions.",
        "",
        "| n | measured eager opc | theoretical (formula) | allocator model | "
        "slack | original failed | retrospective failed |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in data["cases"]:
        if c["problems"]:
            lines.append(
                f"| {c['n']} | unavailable: {'; '.join(c['problems'])} | | | | | |"
            )
            continue
        orig = [k for k, v in c["original_gates"].items() if not v["passed"]]
        retro = [k for k, v in c["retrospective_gates"].items() if not v["passed"]]
        lines.append(
            f"| {c['n']} | {c['measured']['eager_opc']} | "
            f"{c['theoretical']['balanced_chunked']} | "
            f"{c['allocator_model']['eager_opc']} | "
            f"{c['slack_vs_theoretical']['eager_opc']} | "
            f"{', '.join(orig) or '-'} | {', '.join(retro) or '-'} |"
        )
    lines += [
        "",
        "## Measured savings (from measured peaks only)",
        "",
        "| n | eager opc vs reference | compiled opc vs reference | "
        "compiled opc vs op0 | compiled opc = eager opc |",
        "|---|---|---|---|---|",
    ]
    for c in data["cases"]:
        if not c["problems"]:
            m = c["measured_savings"]
            lines.append(
                f"| {c['n']} | {fmt(m['eager_opc_vs_reference'])} | "
                f"{fmt(m['compiled_opc_vs_reference'])} | "
                f"{fmt(m['compiled_opc_vs_op0'])} | "
                f"{m['compiled_opc_equals_eager_opc']} |"
            )
    lines += [
        "",
        "## Theoretical savings (predictions, not measurements)",
        "",
        "| n | formula balanced vs reference | allocator model vs reference |",
        "|---|---|---|",
    ]
    for c in data["cases"]:
        if not c["problems"]:
            t = c["theoretical_savings"]
            lines.append(
                f"| {c['n']} | {fmt(t['balanced_vs_reference'])} | "
                f"{fmt(t['allocator_model_vs_reference'])} |"
            )
    lines += [
        "",
        "## Allocator behaviour and environment",
        "",
        data["config_evidence"]["summary"],
        "",
        "Verified:",
        "",
    ]
    lines += [f"- {a}" for a in data["verified"]]
    lines += ["", "Assumed about the original NSCC environment (not verified):", ""]
    lines += [f"- {a}" for a in data["assumptions"]]
    s = data["summary"]
    lines += [
        "",
        f"Original job: **{s['original_job_status']}**; retrospective: "
        f"**{s['retrospective_status']}**; original memory gates failed: "
        f"{s['original_memory_failures']}; retrospective gates failed: "
        f"{s['retrospective_failures']}.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    result = args.result.resolve()
    out_dir = args.output_dir.resolve()
    if out_dir == result.parent or result.parent in out_dir.parents:
        print(
            "REFUSED: output directory is inside the input's directory", file=sys.stderr
        )
        return 2
    if out_dir.exists():
        print(f"REFUSED: {out_dir} exists", file=sys.stderr)
        return 2
    before = sha256(result)
    data_in = json.loads(result.read_text())

    cases, problems = [], []
    for key, shape in data_in.get("shapes", {}).items():
        hidden, inter, chunk = map(int, key.split("/"))
        with_memory = [n for n, c in shape.get("cases", {}).items() if "memory" in c]
        expect_memory = hidden == MLP.SHAPES[-1][0]
        if expect_memory and not with_memory:
            problems.append(f"{key}: no memory results")
        if not expect_memory:
            continue
        for n_str, case in shape.get("cases", {}).items():
            c = analyze_case(int(n_str), case, hidden, inter, chunk)
            c["shape"] = key
            cases.append(c)
            problems += [f"{key}/{n_str}: {p}" for p in c["problems"]]
    if not cases:
        problems.append("no memory cases found")

    ok_cases = [c for c in cases if not c["problems"]]
    consistent = {
        label: bool(ok_cases)
        and all(all(c["config_consistency"][label].values()) for c in ok_cases)
        for label in CONFIGS
    }
    config_summary = (
        "Measured peaks are consistent with: "
        + (
            ", ".join(k for k, v in consistent.items() if v)
            or "none of the modelled settings"
        )
        + "; inconsistent with: "
        + (", ".join(k for k, v in consistent.items() if not v) or "none")
        + ". The run did not record PYTORCH_ALLOC_CONF / PYTORCH_CUDA_ALLOC_CONF."
    )
    retro_fail = [
        f"{c['shape']}/{c['n']}/{k}"
        for c in ok_cases
        for k, v in c["retrospective_gates"].items()
        if not v["passed"]
    ]
    orig_fail = [
        f"{c['shape']}/{c['n']}/{k}"
        for c in cases
        for k, v in c["original_gates"].items()
        if not v["passed"]
    ]
    status = "inconclusive" if problems else ("passed" if not retro_fail else "failed")
    after = sha256(result)
    all_failures = data_in.get("all_failures")
    original = {
        "status": "unknown"
        if all_failures is None
        else ("failed" if all_failures else "passed"),
        "exit_status": None if all_failures is None else (1 if all_failures else 0),
        "exit_status_source": "derived from result.json all_failures "
        "(validate-e1-op.py exits 1 when any gate fails); not read from PBS",
        "failure_count": None if all_failures is None else len(all_failures),
        "failures": all_failures,
        "failures_by_category": {
            k: len(v) for k, v in data_in.get("failures_by_category", {}).items()
        },
        "note": "The original job's outcome is unchanged by this reanalysis.",
    }
    data = {
        "input": {"path": str(result), "sha256": before, "unchanged": before == after},
        "recorded_torch_versions": sorted(
            {str(p.get("torch_version")) for p in data_in.get("processes", {}).values()}
        ),
        "allocator_model": {
            "torch_version": alloc.TORCH_VERSION,
            "torch_commit": alloc.TORCH_COMMIT,
        },
        "original_job": original,
        "cases": cases,
        "config_evidence": {"consistent": consistent, "summary": config_summary},
        "verified": [
            f"Allocator rules from PyTorch {alloc.TORCH_VERSION} source at "
            f"{alloc.TORCH_COMMIT} (identical to tag v2.14.0): 512-byte "
            "rounding, 2 MiB / 20 MiB segment sizing, large blocks split only "
            "with more than 1 MiB left, best fit, allocated bytes counted per "
            "block (see e1_alloc_model.py).",
            "vLLM and the research scripts set no allocator environment variable.",
            "Expandable segments are inconsistent with the measured peaks "
            "(config_evidence).",
        ],
        "assumptions": [
            "The NSCC wheel (recorded_torch_versions) was built from the same "
            "allocator source as the verified commit.",
            "Allocator settings were default: activate-build.sh and b0.env set "
            "no PYTORCH_ALLOC_CONF / PYTORCH_CUDA_ALLOC_CONF (not recorded by "
            "this run); roundup_power2_divisions, max_split_size and garbage "
            "collection are not modelled.",
            "No reusable free cached block existed when each measured call "
            "started (not recorded in this run; empty_cache ran before each).",
            "One CUDA stream; peaks exclude the input and persistent tensors.",
            "Compiled peaks depend on Inductor buffer planning and are not "
            "modelled; only the original compiled gate applies to them.",
        ],
        "problems": problems,
        "summary": {
            "original_job_status": original["status"],
            "original_job_exit_status": original["exit_status"],
            "retrospective_status": status,
            "original_memory_failures": orig_fail,
            "retrospective_failures": retro_fail,
        },
    }
    if before != after:
        problems.append("input changed during analysis")
        data["summary"]["retrospective_status"] = "inconclusive"
    out_dir.mkdir(parents=True)
    (out_dir / "reanalysis.json").write_text(json.dumps(data, indent=2))
    write_csv(
        out_dir / "memory_cases.csv",
        [
            {
                "shape": c["shape"],
                "n": c["n"],
                **{f"measured_{k}": c["measured"].get(k) for k in MEASURED_KEYS},
                "theoretical_balanced_chunked": c.get("theoretical", {}).get(
                    "balanced_chunked"
                ),
                "theoretical_reference": c.get("theoretical", {}).get("reference"),
                "allocator_model_eager_opc": c.get("allocator_model", {}).get(
                    "eager_opc"
                ),
                "allocator_model_eager_reference": c.get("allocator_model", {}).get(
                    "eager_reference"
                ),
                "slack_eager_opc": c.get("slack_vs_theoretical", {}).get("eager_opc"),
                "original_failed": ";".join(
                    k for k, v in c["original_gates"].items() if not v["passed"]
                ),
                "retrospective_failed": ";".join(
                    k
                    for k, v in c.get("retrospective_gates", {}).items()
                    if not v["passed"]
                ),
                "problems": ";".join(c["problems"]),
            }
            for c in cases
        ],
    )
    write_csv(
        out_dir / "memory_savings.csv",
        [
            {
                "shape": c["shape"],
                "n": c["n"],
                **{f"measured_{k}": v for k, v in c["measured_savings"].items()},
                **{f"theoretical_{k}": v for k, v in c["theoretical_savings"].items()},
            }
            for c in ok_cases
        ],
    )
    (out_dir / "report.md").write_text(report_md(data))
    print(json.dumps(data["summary"] | {"problems": problems}, indent=2))
    if problems:
        return 2
    return 1 if retro_fail else 0


if __name__ == "__main__":
    sys.exit(main())
