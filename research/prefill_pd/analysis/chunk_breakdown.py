# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only per-prompt, per-chunk breakdown of direct prompt-logprob deltas.

    python -I research/prefill_pd/analysis/chunk_breakdown.py \\
        --result R --output-dir OUT [--eager-result E] [--limit L]

R is a validate-e1-compiled result (balanced chunks); E, optionally, a
validate-e1-pdd eager result (fixed chunks). For each direct D1 prompt above
the chunk size, every compared position is placed by scheduler step, chunk
index, chunk size, absolute row, row within the chunk and relative position
in the chunk, and every nonzero prompt-token delta and top-1 flip is listed.
Writes ``breakdown.json`` and ``report.md`` to OUT, which must lie outside R
and E; nothing in R or E is written.

Flips: a reference gap is ``measured``, ``tie_in_ref`` or ``unavailable`` (E1's
top-1 absent from the reference's recorded top-5 plus prompt token). For an
unavailable gap the reference logprob of E1's top-1 is at most the reference's
5th-ranked logprob, so the gap is at least top-1 minus 5th: a lower bound
above the limit is a confirmed violation, otherwise the case is inconclusive.
The limit is the analyzer's ``prompt_logprobs:top1_flips_are_near_ties`` limit
from R's ``analysis.json`` unless ``--limit`` is given; without either, flips
are not classified against a limit.

The eager comparison changes two things at once, execution mode (eager vs
compiled, with different reference arithmetic) and chunking policy (fixed vs
balanced); it cannot attribute a difference to either alone. Explanations are
hypotheses (see ``interpretation``); small deltas or identical later outputs
do not by themselves exclude an implementation error or earlier KV
differences.
"""

import argparse
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_e1_compiled as cc  # noqa: E402

base = cc.base
LIMIT_GATE = "prompt_logprobs:top1_flips_are_near_ties"

INTERPRETATION = {
    "status": "observations only; no cause is established by this breakdown",
    "hypotheses": {
        "gemm_kernel_selection": (
            "cuBLAS may choose its GEMM kernel (tile shape, split-K or stream-K) "
            "by row count, changing the K-summation order for a chunk whose row "
            "count selects a different kernel from the unchunked GEMM. Testable "
            "by naming the kernels per row count on the GPU; not shown here."
        ),
        "implementation_error": (
            "not excluded by this breakdown: small deltas or bit-identical "
            "first chunks do not prove the chunked path correct for every row. "
            "The standalone validation's bitwise chunk-concatenation gates are "
            "the relevant evidence, on random weights."
        ),
        "earlier_kv_differences": (
            "not excluded: identical outputs in later steps do not prove that "
            "every earlier KV entry was identical, only that differences, if "
            "any, did not reach the recorded logprobs."
        ),
    },
    "eager_comparison": (
        "eager fixed chunking and compiled balanced chunking differ in both "
        "execution mode and chunking policy; differences between them cannot be "
        "attributed to the policy alone."
    ),
}


def balanced_parts(n: int, chunk: int) -> list[int]:
    return cc.balanced(n, chunk)


def fixed_parts(n: int, chunk: int) -> list[int]:
    if chunk <= 0 or n <= chunk:
        return [n]
    return [min(chunk, n - s) for s in range(0, n, chunk)]


def locate(row: int, steps: list[int], chunk: int, parts_fn) -> dict | None:
    """Scheduler step, chunk and offsets of one prompt row."""
    step_start = 0
    for si, n in enumerate(steps):
        if row < step_start + n:
            r, start = row - step_start, 0
            parts = parts_fn(n, chunk)
            for ci, size in enumerate(parts):
                if r < start + size:
                    return {
                        "step": si,
                        "step_rows": n,
                        "step_start_row": step_start,
                        "chunk": ci,
                        "chunks": len(parts),
                        "chunk_size": size,
                        "chunk_start_row": step_start + start,
                        "row_in_chunk": r - start,
                        "relative_in_chunk": (r - start) / size,
                    }
                start += size
        step_start += n
    return None


def flip_detail(pr: dict, po: dict, limit: float | None) -> dict:
    first_r = min(pr, key=lambda t: pr[t][1])
    first_o = min(po, key=lambda t: po[t][1])
    out = {
        "ref_top1": [first_r, pr[first_r]],
        "other_top1": [first_o, po[first_o]],
        "ref_entry_for_other_top1": pr.get(first_o),
        "other_entry_for_ref_top1": po.get(first_r),
        "gap_other": po[first_o][0] - po[first_r][0] if first_r in po else None,
        "gap_ref": None,
        "gap_ref_lower_bound": None,
    }
    if first_o in pr:
        gap = pr[first_r][0] - pr[first_o][0]
        out["gap_class"] = (
            "tie_in_ref" if pr[first_o][1] == pr[first_r][1] else "measured"
        )
        out["gap_ref"] = gap
        if limit is None:
            out["verdict"] = "limit_unavailable"
        else:
            out["verdict"] = "within_limit" if gap <= limit else "exceeds_limit"
    else:
        top5 = [v[0] for v in pr.values() if v[1] <= 5]
        bound = pr[first_r][0] - min(top5) if top5 else None
        out["gap_class"] = "unavailable"
        out["gap_ref_lower_bound"] = bound
        if limit is None or bound is None:
            out["verdict"] = "limit_unavailable"
        else:
            out["verdict"] = "confirmed_violation" if bound > limit else "inconclusive"
    return out


def breakdown(ref, other, steps_session, chunk, parts_fn, limit) -> dict:
    fwd = base.request_forward_rows(steps_session, "D1")
    cells, nonzero, flips = {}, [], []
    for rid, r in base.requests_by_id(other, "D1").items():
        if r["prompt_len"] <= chunk:
            continue
        b = base.requests_by_id(ref, "D1")[rid]
        pr_all, po_all = b["prompt_logprobs"], r["prompt_logprobs"]
        steps = fwd.get(rid) or []
        for st in base._position_stats(b["prompt_token_ids"], pr_all, po_all):
            row = st["pos"] - 1
            loc = locate(row, steps, chunk, parts_fn)
            key = (
                rid,
                None if loc is None else loc["step"],
                None if loc is None else loc["chunk"],
            )
            cell = cells.setdefault(
                key,
                {
                    "id": rid,
                    "step": None if loc is None else loc["step"],
                    "step_rows": None if loc is None else loc["step_rows"],
                    "chunk": None if loc is None else loc["chunk"],
                    "chunks": None if loc is None else loc["chunks"],
                    "chunk_size": None if loc is None else loc["chunk_size"],
                    "chunk_start_row": None if loc is None else loc["chunk_start_row"],
                    "positions": 0,
                    "nonzero": 0,
                    "max_delta": 0.0,
                    "flips": 0,
                    "nonzero_rows_in_chunk": [],
                },
            )
            cell["positions"] += 1
            item = {
                "id": rid,
                "pos": st["pos"],
                "row": row,
                "delta": st["delta"],
                "location": loc,
            }
            if st["delta"] > 0:
                cell["nonzero"] += 1
                cell["max_delta"] = max(cell["max_delta"], st["delta"])
                if loc is not None:
                    cell["nonzero_rows_in_chunk"].append(loc["row_in_chunk"])
                nonzero.append(item)
            if st["top1_flip"]:
                cell["flips"] += 1
                pr, po = pr_all[st["pos"]], po_all[st["pos"]]
                flips.append({**item, **flip_detail(pr, po, limit)})
    for cell in cells.values():
        rows = sorted(cell.pop("nonzero_rows_in_chunk"))
        size = cell["chunk_size"]
        if rows:
            q = [
                rows[min(len(rows) - 1, math.floor(f * len(rows)))]
                for f in (0.0, 0.25, 0.5, 0.75)
            ] + [rows[-1]]
            cell["nonzero_row_in_chunk_quantiles"] = q
            cell["nonzero_relative_quantiles"] = (
                None if not size else [round(x / size, 4) for x in q]
            )
        else:
            cell["nonzero_row_in_chunk_quantiles"] = None
            cell["nonzero_relative_quantiles"] = None
    by_prompt = {}
    for cell in cells.values():
        p = by_prompt.setdefault(
            cell["id"], {"positions": 0, "nonzero": 0, "flips": 0, "max_delta": 0.0}
        )
        p["positions"] += cell["positions"]
        p["nonzero"] += cell["nonzero"]
        p["flips"] += cell["flips"]
        p["max_delta"] = max(p["max_delta"], cell["max_delta"])
    verdicts, classes = {}, {}
    for f in flips:
        verdicts[f["verdict"]] = verdicts.get(f["verdict"], 0) + 1
        classes[f["gap_class"]] = classes.get(f["gap_class"], 0) + 1
    order = sorted(cells, key=lambda k: (k[0], k[1] or 0, k[2] or 0))
    return {
        "chunk_size_limit": chunk,
        "cells": [cells[k] for k in order],
        "by_prompt": dict(sorted(by_prompt.items())),
        "totals": {
            "positions": sum(p["positions"] for p in by_prompt.values()),
            "nonzero": len(nonzero),
            "flips": len(flips),
            "flips_by_gap_class": classes,
            "flips_by_verdict": verdicts,
        },
        "nonzero": nonzero,
        "flips": flips,
    }


def limit_from_analysis(result: Path) -> float | None:
    path = result / "analysis.json"
    if not path.exists():
        return None
    for g in json.loads(path.read_text()).get("gates", []):
        if g.get("name") == LIMIT_GATE and isinstance(g.get("limit"), (int, float)):
            return float(g["limit"])
    return None


def compare_modes(compiled: dict, eager: dict) -> dict:
    out = {}
    for rid in sorted(set(compiled["by_prompt"]) | set(eager["by_prompt"])):
        c, e = compiled["by_prompt"].get(rid), eager["by_prompt"].get(rid)
        out[rid] = {
            "compiled_balanced": c,
            "eager_fixed": e,
            "compiled_chunks": [
                [x["step"], x["chunk"], x["chunk_size"], x["nonzero"]]
                for x in compiled["cells"]
                if x["id"] == rid
            ],
            "eager_chunks": [
                [x["step"], x["chunk"], x["chunk_size"], x["nonzero"]]
                for x in eager["cells"]
                if x["id"] == rid
            ],
        }
    return out


def fmt(v) -> str:
    if v is None:
        return "unavailable"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def table(title: str, b: dict) -> list[str]:
    out = [
        "",
        f"## {title}",
        "",
        "| Prompt | Step (rows) | Chunk | Size | Start row | Positions | Nonzero "
        "| Max delta | Nonzero row-in-chunk q0/25/50/75/100 | Relative | Flips |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for c in b["cells"]:
        out.append(
            f"| {c['id']} | {fmt(c['step'])} ({fmt(c['step_rows'])}) "
            f"| {fmt(c['chunk'])}/{fmt(c['chunks'])} | {fmt(c['chunk_size'])} "
            f"| {fmt(c['chunk_start_row'])} | {c['positions']} | {c['nonzero']} "
            f"| {fmt(c['max_delta'])} | {fmt(c['nonzero_row_in_chunk_quantiles'])} "
            f"| {fmt(c['nonzero_relative_quantiles'])} | {c['flips']} |"
        )
    t = b["totals"]
    out += [
        "",
        f"Totals: {t['nonzero']} nonzero of {t['positions']} positions, "
        f"{t['flips']} flips; by gap class {t['flips_by_gap_class']}; by "
        f"verdict {t['flips_by_verdict']}.",
        "",
    ]
    if b["flips"]:
        out += [
            "| Prompt | Pos | Chunk/size | Row in chunk | Delta | Gap class "
            "| Gap ref | Lower bound | Gap other | Verdict |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for f in b["flips"]:
            loc = f["location"] or {}
            out.append(
                f"| {f['id']} | {f['pos']} | {fmt(loc.get('chunk'))}/"
                f"{fmt(loc.get('chunk_size'))} | {fmt(loc.get('row_in_chunk'))} "
                f"| {fmt(f['delta'])} | {f['gap_class']} | {fmt(f['gap_ref'])} "
                f"| {fmt(f['gap_ref_lower_bound'])} | {fmt(f['gap_other'])} "
                f"| {f['verdict']} |"
            )
    return out


def markdown(d: dict) -> str:
    out = [
        "# Per-chunk breakdown of direct prompt-logprob deltas",
        "",
        f"Compiled result: `{d['result']}`; eager result: "
        f"`{d['eager_result']}`. Nothing in either was written. Flip limit: "
        f"{fmt(d['limit'])} ({d['limit_source']}).",
        "",
        "Verdicts: `within_limit` and `exceeds_limit` are measured gaps; "
        "`confirmed_violation` means even the lower bound of an unavailable "
        "gap exceeds the limit; `inconclusive` means the lower bound does not, "
        "so the true gap may or may not.",
    ]
    for key, b in d["compiled"].items():
        out += table(f"Compiled (balanced chunks), {key}", b)
    if d.get("eager") is not None:
        out += table("Eager (fixed chunks), direct-off vs direct-on", d["eager"])
        out += [
            "",
            "## Eager fixed vs compiled balanced, per prompt",
            "",
            d["interpretation"]["eager_comparison"],
            "",
            "| Prompt | Compiled nonzero/positions | Compiled max | Eager "
            "nonzero/positions | Eager max | Compiled chunks [step, chunk, size, "
            "nonzero] | Eager chunks |",
            "|---|---|---|---|---|---|---|",
        ]
        for rid, v in d["mode_comparison"].items():
            c, e = v["compiled_balanced"] or {}, v["eager_fixed"] or {}
            out.append(
                f"| {rid} | {fmt(c.get('nonzero'))}/{fmt(c.get('positions'))} "
                f"| {fmt(c.get('max_delta'))} | {fmt(e.get('nonzero'))}/"
                f"{fmt(e.get('positions'))} | {fmt(e.get('max_delta'))} "
                f"| {v['compiled_chunks']} | {v['eager_chunks']} |"
            )
    it = d["interpretation"]
    out += [
        "",
        "## Interpretation: hypotheses, not findings",
        "",
        f"Status: {it['status']}.",
        "",
    ]
    out += [f"- {k}: {v}" for k, v in it["hypotheses"].items()]
    return "\n".join(out) + "\n"


def inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eager-result", type=Path)
    parser.add_argument("--limit", type=float)
    args = parser.parse_args()
    result, out_dir = args.result.resolve(), args.output_dir.resolve()
    eager_root = args.eager_result.resolve() if args.eager_result else None
    roots = [result] + ([eager_root] if eager_root else [])
    if any(inside(out_dir, r) for r in roots):
        print("refusing: --output-dir must be outside the result directories")
        return 2
    try:
        s = {n: cc.load(result, n) for n in ("direct-off", "direct-op", "direct-on")}
        e = (
            {n: base.load_session(eager_root, n) for n in ("direct-off", "direct-on")}
            if eager_root
            else None
        )
    except Exception as exc:
        print(f"cannot load sessions: {type(exc).__name__}: {exc}")
        return 2
    limit, source = args.limit, "--limit"
    if limit is None:
        limit = limit_from_analysis(result)
        source = f"{LIMIT_GATE} in analysis.json" if limit is not None else "none"
    chunk = s["direct-on"]["meta"]["prefill_chunk_size"]
    compiled = {}
    for a, b in (
        ("direct-off", "direct-on"),
        ("direct-op", "direct-on"),
        ("direct-off", "direct-op"),
    ):
        compiled[f"{a} vs {b}"] = breakdown(
            s[a], s[b], s["direct-on"], chunk, balanced_parts, limit
        )
    ctl = {**s["direct-off"], "sets": {"D1": s["direct-off"]["sets"]["D1c"]}}
    compiled["control direct-off D1 vs D1c (placed by E1-on chunks)"] = breakdown(
        s["direct-off"], ctl, s["direct-on"], chunk, balanced_parts, limit
    )
    d = {
        "result": str(result),
        "eager_result": str(eager_root) if eager_root else None,
        "limit": limit,
        "limit_source": source,
        "compiled": compiled,
        "eager": None,
        "mode_comparison": None,
        "interpretation": INTERPRETATION,
    }
    if e is not None:
        echunk = e["direct-on"]["meta"]["prefill_chunk_size"]
        d["eager"] = breakdown(
            e["direct-off"], e["direct-on"], e["direct-on"], echunk, fixed_parts, limit
        )
        d["mode_comparison"] = compare_modes(
            compiled["direct-off vs direct-on"], d["eager"]
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "breakdown.json").write_text(json.dumps(d, indent=1, default=str))
    report = markdown(d)
    (out_dir / "report.md").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
