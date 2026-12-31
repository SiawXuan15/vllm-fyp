# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only diagnosis of a failed validate-e1-compiled result.

    python -I research/prefill_pd/analysis/diagnose_e1_compiled.py \\
        --result R --output-dir OUT [--eager-analysis A] [--compare-caches]

Reads one result directory (and optionally the eager job's analysis.json) and
writes ``diagnosis.json`` and ``report.md`` to OUT, which must lie outside R.
Nothing in R is written. It explains the gates; it never re-gates and never
changes a threshold. Sections:

* failed gates as the analyzer recorded them (``analysis.json``);
* per session and role: exec record, KV capacity, compile evidence and every
  ``Recompiling function`` line, placed against startup and the first request;
* inactive PDD sets: per request and session pair, which fields differ, the
  first differing token and logprob, and the prefill and decode steps, op
  records and prefix-cache counters of that request;
* direct D1 prompts up to the chunk size: prompt-logprob differences per pair,
  plus each session's own D1 vs D1r repeat;
* direct D1 prompts above the chunk size: deltas by balanced-chunk position,
  the largest deltas and every top-1 flip with its gap classified as measured,
  tied or unavailable (the analyzer stores an unavailable gap as infinity,
  which ``jq`` prints as DBL_MAX);
* whether the recorded logprobs sit on a BF16 logit grid;
* with ``--compare-caches``: the per-arm compile caches (graph code and
  Inductor autotuning results) compared across off, op and on.

Everything reported is an observation from the recorded files. Explanations
are hypotheses, listed separately in ``interpretation`` with what each
observation can and cannot show. In particular, differing cache entries show
only that two independent compilations chose differently; they do not show
that a differing kernel produced the output differences, which would need a
controlled rerun.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

import regex as re

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_e1_compiled as cc  # noqa: E402

base = cc.base
GEN_PAIRS = (("op", "on"), ("off-a", "on"), ("off-a", "op"), ("off-a", "off-b"))
DIRECT_PAIRS = (
    ("direct-op", "direct-on"),
    ("direct-off", "direct-on"),
    ("direct-off", "direct-op"),
)
GRID = 2.0**-7  # BF16 spacing in [1, 2); every BF16 value >= 1 is a multiple
GRID_TOL = 2e-5  # fp32 rounding of log_softmax at these magnitudes
RECOMPILE = re.compile(r"Recompiling function (\S+)")
VLLM_TS = re.compile(r"\b(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d)\b")
TORCH_TS = re.compile(r"^[EIVW](\d\d)(\d\d) (\d\d):(\d\d):(\d\d)\.(\d+)")
STARTUP_DONE = "Application startup complete"
FIRST_REQUEST = re.compile(r"POST /v1/")


def finite(v):
    return v if isinstance(v, (int, float)) and math.isfinite(v) else None


# ------------------------------------------------------------ logs and records


def timestamp(line: str):
    m = TORCH_TS.match(line)
    if m:
        mo, d, h, mi, s, frac = m.groups()
        return (int(mo), int(d), int(h), int(mi), int(s) + float(f"0.{frac}"))
    m = VLLM_TS.search(line)
    if m:
        mo, d, h, mi, s = map(int, m.groups())
        return (mo, d, h, mi, float(s))
    return None


def recompiles(log: str) -> dict:
    lines = log.splitlines()
    startup = next((i for i, x in enumerate(lines) if STARTUP_DONE in x), None)
    first_req = next((i for i, x in enumerate(lines) if FIRST_REQUEST.search(x)), None)
    ts = {"startup_complete": None, "first_request": None}
    if startup is not None:
        ts["startup_complete"] = timestamp(lines[startup])
    if first_req is not None:
        ts["first_request"] = timestamp(lines[first_req])
    events = []
    for i, line in enumerate(lines):
        m = RECOMPILE.search(line)
        if not m:
            continue
        if startup is None:
            where = "unclassified: no startup-complete line"
        elif i < startup:
            where = "startup"
        elif first_req is not None and i > first_req:
            where = "after_first_request"
        else:
            where = "after_startup_before_first_request"
        events.append(
            {
                "line": i + 1,
                "function": m.group(1),
                "phase_by_line_order": where,
                "timestamp": timestamp(line),
                "reason": [x.strip() for x in lines[i + 1 : i + 5] if x.strip()],
            }
        )
    return {
        "count": len(events),
        "after_startup": sum(e["phase_by_line_order"] != "startup" for e in events),
        "markers": {
            "startup_complete_line": None if startup is None else startup + 1,
            "first_request_line": None if first_req is None else first_req + 1,
            **ts,
        },
        "events": events,
    }


def session_overview(x: dict) -> dict:
    roles = ("prefill", "decode") if x["meta"]["kind"] == "pdd" else ("prefill",)
    out = {}
    for role in roles:
        log = x["log_text"].get(role)
        exec_records = x["exec"].get(role) or []
        out[role] = {
            "exec": exec_records[0] if exec_records else None,
            "exec_records": len(exec_records),
            "log_values": x["logs"].get(role, {}),
            "compile_evidence": None if log is None else base.compile_evidence(log),
            "recompiles": None if log is None else recompiles(log),
            "op_records_before_first_step": None,
        }
        steps = [s for s in x["steps"].get(role, []) if s["tokens"] > 0]
        ops = x["ops"].get(role, [])
        if ops and steps:
            out[role]["op_records_before_first_step"] = sum(
                r["t0"] < steps[0]["t0"] for r in ops
            )
    return out


def exec_differences(a: dict, b: dict) -> dict:
    out = {}
    for role in set(a["exec"]) | set(b["exec"]):
        ra = (a["exec"].get(role) or [{}])[0]
        rb = (b["exec"].get(role) or [{}])[0]
        keys = (set(ra) | set(rb)) - {"t0", "t1", "pid"}
        out[role] = {
            k: [ra.get(k), rb.get(k)] for k in sorted(keys) if ra.get(k) != rb.get(k)
        }
    return out


def window(records: list, r: dict) -> list:
    return [x for x in records if r["t_send"] <= x["t0"] <= r["t_end"]]


def request_activity(x: dict, r: dict) -> dict:
    out = {}
    for role in ("prefill", "decode"):
        steps = [s for s in window(x["steps"].get(role, []), r) if s["tokens"] > 0]
        tokens = [s["tokens"] for s in steps]
        out[role] = {
            "steps": len(steps),
            "tokens_first": tokens[:4],
            "tokens_total": sum(tokens),
            "max_requests_in_step": max(
                (s.get("requests", 0) for s in steps), default=0
            ),
        }
    ops = window(x["ops"].get("prefill", []), r)
    out["prefill_op_records"] = [
        {
            "rows": o.get("rows"),
            "chunkings": o.get("chunkings"),
            "layers": o.get("layers"),
        }
        for o in ops
    ]
    return out


def prefix_cache_deltas(x: dict, set_name: str) -> dict:
    s = x["sets"][set_name]
    out = {}
    for label, after in (s.get("metrics_after") or {}).items():
        before = (s.get("metrics_before") or {}).get(label, {})
        out[label] = {
            k: after[k] - before.get(k, 0.0)
            for k in after
            if "prefix_cache" in k and isinstance(after[k], (int, float))
        }
    return out


# ------------------------------------------------------------ generation


def generation_difference(a: dict, b: dict) -> dict:
    ta, tb = a.get("token_ids") or [], b.get("token_ids") or []
    k = next((i for i, (p, q) in enumerate(zip(ta, tb)) if p != q), None)
    if k is None and len(ta) != len(tb):
        k = min(len(ta), len(tb))
    la, lb = a.get("logprobs") or [], b.get("logprobs") or []
    end = min(len(la), len(lb), len(ta) if k is None else k)
    lp = [i for i in range(end) if la[i] != lb[i]]
    deltas = [
        abs(la[i] - lb[i])
        for i in lp
        if finite(la[i]) is not None and finite(lb[i]) is not None
    ]
    top_a, top_b = a.get("top_logprobs") or [], b.get("top_logprobs") or []
    top = next(
        (i for i in range(min(len(top_a), len(top_b))) if top_a[i] != top_b[i]), None
    )
    out = {
        "fields": base.outputs_identical(a, b, cc.GEN_KEYS),
        "first_token_divergence": k,
        "first_logprob_difference": lp[0] if lp else None,
        "logprob_positions_differing_before_divergence": len(lp),
        "max_abs_logprob_delta_before_divergence": max(deltas, default=0.0),
        "first_top_logprobs_difference": top,
        "output_len": len(ta),
    }
    if k is not None and k < min(len(ta), len(tb)):
        ra = top_a[k] if k < len(top_a) else None
        rb = top_b[k] if k < len(top_b) else None
        out["at_divergence"] = {
            "tokens": [ta[k], tb[k]],
            "gap_ref": finite(base._gap(ra or {}, ta[k], tb[k])),
            "gap_ref_available": str(tb[k]) in (ra or {}) and str(ta[k]) in (ra or {}),
            "top_ref": ra,
            "top_other": rb,
        }
    return out


def inactive_report(s: dict) -> dict:
    off, op, on = s["off-a"], s["op"], s["on"]
    chunk = on["meta"]["prefill_chunk_size"]
    sets = cc.inactive_sets((off, op, on), chunk)
    out = {"inactive_sets": sets, "requests": {}}
    for st in sets:
        for rid in base.requests_by_id(off, st):
            entry = {"set": st, "pairs": {}, "activity": {}, "prefix_cache": {}}
            for a, b in GEN_PAIRS:
                ra = base.requests_by_id(s[a], st).get(rid)
                rb = base.requests_by_id(s[b], st).get(rid)
                if ra is None or rb is None:
                    entry["pairs"][f"{a} vs {b}"] = "unavailable: request missing"
                    continue
                entry["pairs"][f"{a} vs {b}"] = generation_difference(ra, rb)
            for n in ("off-a", "op", "on"):
                r = base.requests_by_id(s[n], st).get(rid)
                entry["activity"][n] = None if r is None else request_activity(s[n], r)
            out["requests"][rid] = entry
        out.setdefault("prefix_cache_by_set", {})[st] = {
            n: prefix_cache_deltas(s[n], st) for n in ("off-a", "op", "on")
        }
    return out


def generation_report(s: dict) -> dict:
    """Divergences in active sequential and concurrent sets, with ids."""
    on = s["on"]
    chunk = on["meta"]["prefill_chunk_size"]
    active = [
        st
        for st in base.PDD_SEQ_SETS
        if any(f["mlp_rows"][0] > chunk for f in base.set_forwards(on, st, "prefill"))
    ]
    out = {"active_sequential_sets": active}
    for a, b in (("off-a", "on"), ("op", "on"), ("off-a", "ctrl")):
        rows = []
        for st in active + list(base.PDD_CONC_SETS):
            rb = base.requests_by_id(s[b], st)
            for rid, r in base.requests_by_id(s[a], st).items():
                if rid in rb:
                    c = base.compare_generation(r, rb[rid])
                    rows.append({"set": st, "id": rid, **c})
        divs = [r for r in rows if r["first_divergence"] is not None]
        deltas = [(d, r["id"], i) for r in rows for i, d in enumerate(r["deltas"])]
        top = sorted(deltas, reverse=True)[:5]
        out[f"{a} vs {b}"] = {
            "requests": len(rows),
            "divergences": [
                {
                    "set": r["set"],
                    "id": r["id"],
                    "position": r["first_divergence"],
                    "gap_ref": finite(r["gap_ref"]),
                    "gap_ref_available": math.isfinite(r["gap_ref"]),
                    "cross_top5": r["cross_top5"],
                }
                for r in divs
            ],
            "largest_deltas": [{"delta": d, "id": i, "position": p} for d, i, p in top],
        }
    return out


# ------------------------------------------------------------ direct prompts


def prompt_lp_difference(a: list, b: list, prompt: list) -> dict:
    diff, deltas, topdiff = [], [], 0
    for i in range(1, min(len(a), len(b), len(prompt))):
        pa, pb = a[i] or {}, b[i] or {}
        tok = str(prompt[i])
        if pa != pb:
            topdiff += 1
        if tok in pa and tok in pb and pa[tok][0] != pb[tok][0]:
            diff.append(i)
            deltas.append(abs(pa[tok][0] - pb[tok][0]))
    return {
        "positions": max(0, min(len(a), len(b), len(prompt)) - 1),
        "prompt_token_positions_differing": len(diff),
        "first_differing_position": diff[0] if diff else None,
        "last_differing_position": diff[-1] if diff else None,
        "max_abs_delta": max(deltas, default=0.0),
        "positions_with_any_top5_difference": topdiff,
    }


def direct_inactive(s: dict) -> dict:
    chunk = s["direct-on"]["meta"]["prefill_chunk_size"]
    out = {}
    for rid, r in base.requests_by_id(s["direct-off"], "D1").items():
        if r["prompt_len"] > chunk:
            continue
        prompt = r["prompt_token_ids"] or []
        e = {"prompt_len": r["prompt_len"]}
        for a, b in DIRECT_PAIRS:
            ra = base.requests_by_id(s[a], "D1")[rid]["prompt_logprobs"]
            rb = base.requests_by_id(s[b], "D1")[rid]["prompt_logprobs"]
            e[f"{a} vs {b}"] = prompt_lp_difference(ra, rb, prompt)
        for n in ("direct-off", "direct-op", "direct-on"):
            d1 = base.requests_by_id(s[n], "D1")[rid]["prompt_logprobs"]
            d1r = base.requests_by_id(s[n], "D1r")[rid]["prompt_logprobs"]
            e[f"{n} D1 vs D1r"] = prompt_lp_difference(d1, d1r, prompt)
        out[rid] = e
    return out


def locate(row: int, forwards: list[int], chunk: int):
    offset = 0
    for si, n in enumerate(forwards):
        if row < offset + n:
            r, start = row - offset, 0
            parts = cc.balanced(n, chunk)
            for ci, c in enumerate(parts):
                if r < start + c:
                    return {
                        "step": si,
                        "step_rows": n,
                        "chunk": ci,
                        "chunks": len(parts),
                        "row_in_chunk": r - start,
                    }
                start += c
        offset += n
    return None


def region(loc) -> str:
    if loc is None:
        return "unknown"
    if loc["chunks"] == 1:
        return "unchunked_step"
    return "first_chunk" if loc["chunk"] == 0 else "later_chunk"


def flip_detail(pr: dict, po: dict) -> dict:
    first_r = min(pr, key=lambda t: pr[t][1])
    first_o = min(po, key=lambda t: po[t][1])
    ties_r = sorted(t for t in pr if pr[t][1] == pr[first_r][1])
    ties_o = sorted(t for t in po if po[t][1] == po[first_o][1])
    if first_o not in pr:
        cls, gap = "unavailable", None
    else:
        gap = pr[first_r][0] - pr[first_o][0]
        cls = "tie_in_ref" if pr[first_o][1] == pr[first_r][1] else "measured"
    return {
        "ref_top1": [first_r, pr[first_r]],
        "other_top1": [first_o, po[first_o]],
        "ref_entry_for_other_top1": pr.get(first_o),
        "other_entry_for_ref_top1": po.get(first_r),
        "rank1_ties_ref": ties_r,
        "rank1_ties_other": ties_o,
        "gap_class": cls,
        "gap_ref": gap,
        "gap_ref_grid_units": None if gap is None else gap / GRID,
    }


def logit_gap_changes(pr: dict, po: dict, tok: str) -> dict:
    """Change of l_t - l_tok for tokens in both dicts (log-sum-exp cancels)."""
    out = {}
    for t in pr:
        if t != tok and t in po and tok in pr and tok in po:
            change = (po[t][0] - po[tok][0]) - (pr[t][0] - pr[tok][0])
            out[t] = {"change": change, "grid_units": change / GRID}
    return out


def direct_active(s: dict, ref_name: str, other_name: str, top_n: int = 10) -> dict:
    ref, other = s[ref_name], s[other_name]
    chunk = s["direct-on"]["meta"]["prefill_chunk_size"]
    fwd = base.request_forward_rows(s["direct-on"], "D1")
    rows, flips, by_region = [], [], {}
    for rid, r in base.requests_by_id(other, "D1").items():
        if r["prompt_len"] <= chunk:
            continue
        b = base.requests_by_id(ref, "D1")[rid]
        prompt = b["prompt_token_ids"]
        pr_all, po_all = b["prompt_logprobs"], r["prompt_logprobs"]
        for st in base._position_stats(prompt, pr_all, po_all):
            loc = locate(st["pos"] - 1, fwd.get(rid) or [], chunk)
            item = {"id": rid, **st, "location": loc, "region": region(loc)}
            rows.append(item)
            by_region.setdefault(item["region"], []).append(st["delta"])
            if st["top1_flip"]:
                pr, po = pr_all[st["pos"]], po_all[st["pos"]]
                flips.append(
                    {
                        "id": rid,
                        "pos": st["pos"],
                        "location": loc,
                        "delta": st["delta"],
                        **flip_detail(pr, po),
                    }
                )
    rows.sort(key=lambda x: -x["delta"])
    largest = []
    for item in rows[:top_n]:
        b = base.requests_by_id(ref, "D1")[item["id"]]
        r = base.requests_by_id(other, "D1")[item["id"]]
        tok = str(b["prompt_token_ids"][item["pos"]])
        pr, po = b["prompt_logprobs"][item["pos"]], r["prompt_logprobs"][item["pos"]]
        largest.append(
            {
                "id": item["id"],
                "pos": item["pos"],
                "token": tok,
                "delta": item["delta"],
                "location": item["location"],
                "ref": pr.get(tok),
                "other": po.get(tok),
                "ref_top": pr,
                "other_top": po,
                "logit_gap_changes": logit_gap_changes(pr, po, tok),
            }
        )

    def stats(v: list[float]) -> dict:
        if not v:
            return {"positions": 0}
        w = sorted(v)
        return {
            "positions": len(w),
            "mean": statistics.fmean(w),
            "p99": w[math.ceil(0.99 * len(w)) - 1],
            "max": w[-1],
            "nonzero": sum(x > 0 for x in w),
        }

    classes = {}
    for f in flips:
        classes[f["gap_class"]] = classes.get(f["gap_class"], 0) + 1
    measured = [f["gap_ref"] for f in flips if f["gap_class"] != "unavailable"]
    return {
        "all": stats([x["delta"] for x in rows]),
        "by_region": {k: stats(v) for k, v in sorted(by_region.items())},
        "largest": largest,
        "flips": {
            "count": len(flips),
            "by_gap_class": classes,
            "max_measured_gap_ref": max(measured, default=None),
            "items": flips,
        },
    }


def bf16_grid(s: dict, name: str = "direct-off") -> dict:
    """Do differences between recorded logprobs at a position sit on 2^-7?"""
    on_grid = total = 0
    worst = 0.0
    for r in base.requests_by_id(s[name], "D1").values():
        for pos in r["prompt_logprobs"][1:]:
            vals = sorted({v[0] for v in (pos or {}).values()})
            for x, y in zip(vals, vals[1:]):
                units = (y - x) / GRID
                residual = abs(units - round(units)) * GRID
                total += 1
                on_grid += residual <= GRID_TOL
                worst = max(worst, residual)
    return {
        "session": name,
        "differences": total,
        "on_2^-7_grid": on_grid,
        "fraction": on_grid / total if total else None,
        "tolerance": GRID_TOL,
        "max_residual": worst,
    }


# ------------------------------------------------------------ compile caches


def cache_inventory(root: Path) -> dict:
    graphs, best, kernels = {}, {}, set()
    for p in sorted(root.rglob("*")) if root.is_dir() else []:
        if not p.is_file():
            continue
        if p.name in ("computation_graph.py", "transformed_code.py"):
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            graphs.setdefault(p.name, set()).add(digest)
        elif p.suffix == ".best_config":
            try:
                cfg = json.loads(p.read_text())
            except ValueError:
                cfg = {"unreadable": True}
            src = p.with_suffix(".py")
            kernel = None
            if src.exists():
                kernel = next(
                    (
                        ln.split("(")[0][4:]
                        for ln in src.read_text(errors="replace").splitlines()
                        if ln.startswith("def triton_")
                    ),
                    None,
                )
            best[p.stem] = {"config": cfg, "kernel": kernel}
        elif p.suffix == ".py" and "inductor_cache" in p.parts:
            kernels.add(p.stem)
    return {"graphs": graphs, "best_configs": best, "inductor_sources": kernels}


TIMING_KEYS = {"time_taken_ms", "triton_cache_hash"}


def compare_caches(result: Path) -> dict:
    arms = {a: cache_inventory(result / "vllm-cache" / a) for a in ("off", "op", "on")}
    out = {
        "present": {a: (result / "vllm-cache" / a).is_dir() for a in arms},
        "counts": {
            a: {
                "graph_files": {k: len(v) for k, v in x["graphs"].items()},
                "best_configs": len(x["best_configs"]),
                "inductor_sources": len(x["inductor_sources"]),
            }
            for a, x in arms.items()
        },
        "pairs": {},
    }
    for a, b in (("op", "on"), ("off", "op"), ("off", "on")):
        x, y = arms[a], arms[b]
        common = set(x["best_configs"]) & set(y["best_configs"])
        differ = []
        for k in sorted(common):
            cx = {
                k2: v
                for k2, v in x["best_configs"][k]["config"].items()
                if k2 not in TIMING_KEYS
            }
            cy = {
                k2: v
                for k2, v in y["best_configs"][k]["config"].items()
                if k2 not in TIMING_KEYS
            }
            if cx != cy:
                differ.append(
                    {
                        "kernel_hash": k,
                        "kernel": x["best_configs"][k]["kernel"],
                        a: cx,
                        b: cy,
                    }
                )
        out["pairs"][f"{a} vs {b}"] = {
            "graph_files_identical": {
                name: x["graphs"].get(name) == y["graphs"].get(name)
                for name in set(x["graphs"]) | set(y["graphs"])
            },
            "inductor_sources_common": len(
                x["inductor_sources"] & y["inductor_sources"]
            ),
            f"inductor_sources_only_{a}": len(
                x["inductor_sources"] - y["inductor_sources"]
            ),
            f"inductor_sources_only_{b}": len(
                y["inductor_sources"] - x["inductor_sources"]
            ),
            "best_configs_common": len(common),
            "best_configs_differing": len(differ),
            "differing": differ[:20],
        }
    return out


# ------------------------------------------------------------ report


def eager_reference(path: Path) -> dict:
    d = json.loads(path.read_text())
    data = d.get("data", {})
    pl = data.get("prompt_logprobs", {})
    gen = data.get("generation", {})
    keep = (
        "positions",
        "mean_abs_delta",
        "p99_abs_delta",
        "max_abs_delta",
        "top1_flips",
        "top1_flip_rate",
        "max_flip_gap_ref",
    )
    return {
        "status": d.get("status"),
        "gate_count": d.get("gate_count"),
        "prompt_logprobs": {
            k: {m: v.get(m) for m in keep}
            for k, v in pl.items()
            if isinstance(v, dict) and k in ("e1_vs_off", "control_vs_off")
        },
        "generation": {
            k: {
                m: gen[k].get(m)
                for m in ("divergences", "mean_abs_delta", "max_abs_delta")
            }
            for k in ("e1_vs_off", "control_vs_off")
            if isinstance(gen.get(k), dict)
        },
    }


def failed_gates(result: Path) -> dict:
    path = result / "analysis.json"
    if not path.exists():
        return {"available": False}
    d = json.loads(path.read_text())
    failed = [g for g in d.get("gates", []) if not g.get("passed")]
    return {
        "available": True,
        "status": d.get("status"),
        "gate_count": d.get("gate_count"),
        "constants": d.get("constants"),
        "failed": [
            {k: (v[:10] if isinstance(v, list) else v) for k, v in g.items()}
            for g in failed
        ],
    }


def position(v) -> str:
    return "none" if v is None else str(v)


def fmt(v, digits: int = 6) -> str:
    if v is None:
        return "unavailable"
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


INTERPRETATION = {
    "status": "observations only; no cause is established by this diagnosis",
    "hypotheses": {
        "H1_independent_tuning": (
            "op and on compiled into separate caches and may have made different "
            "benchmark-driven Inductor choices. Supported, not proven, by "
            "differing best configs of kernels whose graph code is identical."
        ),
        "H2_pdd_or_decode_only": (
            "the difference arises in PDD (decode worker or PDD prefill state), "
            "not in prefill numerics. Supported if direct-op and direct-on agree "
            "bitwise on prompts up to the chunk size while PDD S1 differs."
        ),
        "H3_startup_state": (
            "chunked profile and warmup runs, a different first shape for the "
            "inner SiluAndMul compile, or more KV blocks change later results. "
            "Low prior: pointwise and attention arithmetic should not depend on "
            "them."
        ),
        "active_bf16_gemm_shape": (
            "balanced chunks change MLP GEMM row counts, so cuBLAS may reduce in "
            "a different order; one-ulp BF16 logit changes then give the large "
            "deltas. Consistent if logit-gap changes are whole grid multiples."
        ),
    },
    "limits": [
        "Differing cache entries do not show that those kernels caused the "
        "output differences; equal entries do not exclude H1 (tuning can also "
        "happen outside the files compared).",
        "Recompile phases rely on log line order, cross-checked by timestamps.",
        "An unavailable flip gap is not a measured gap; it is excluded from the "
        "largest measured gap and counted separately.",
        "A cause can only be confirmed by a controlled rerun (for example two op "
        "runs with separate cold caches, or deterministic Inductor settings).",
    ],
}


def markdown(d: dict) -> str:
    out = ["# Compiled E1 correctness: read-only diagnosis", ""]
    out += [
        f"Result: `{d['result']}`. Nothing in it was written. This report "
        "explains the analyzer's gates; it does not re-gate them.",
        "",
    ]
    g = d["analysis"]
    if g["available"]:
        out += [f"## Failed gates ({len(g['failed'])} of {g['gate_count']})", ""]
        for f in g["failed"]:
            extra = {k: v for k, v in f.items() if k not in ("name", "passed")}
            out.append(f"- `{f['name']}`: {json.dumps(extra, default=str)[:300]}")
    else:
        out.append("analysis.json: unavailable")
    out += [
        "",
        "## Recompiles and KV capacity",
        "",
        "| Session | Role | KV tokens | Recompiles | Outside startup | Functions |",
        "|---|---|---|---|---|---|",
    ]
    for n, roles in d["sessions"].items():
        for role, v in roles.items():
            rc = v["recompiles"] or {}
            fns = sorted({e["function"] for e in rc.get("events", [])})
            out.append(
                f"| {n} | {role} | {fmt(v['log_values'].get('gpu_kv_cache_tokens'))} "
                f"| {fmt(rc.get('count'))} | {fmt(rc.get('after_startup'))} "
                f"| {', '.join(fns) or '-'} |"
            )
    out += [
        "",
        "## Exec record differences, op vs on",
        "",
        f"`{json.dumps(d['exec_differences_op_on'], default=str)}`",
        "",
        "## Inactive PDD requests",
        "",
    ]
    ina = d["inactive"]
    out.append(f"Inactive sets: {ina['inactive_sets']}")
    out += [
        "",
        "| Request | Pair | Fields | First token div. | First logprob diff. "
        "| Max delta before div. |",
        "|---|---|---|---|---|---|",
    ]
    for rid, e in ina["requests"].items():
        for pair, v in e["pairs"].items():
            if isinstance(v, str):
                out.append(f"| {rid} | {pair} | {v} | | | |")
                continue
            out.append(
                f"| {rid} | {pair} | {', '.join(v['fields']) or 'identical'} "
                f"| {position(v['first_token_divergence'])} "
                f"| {position(v['first_logprob_difference'])} "
                f"| {fmt(v['max_abs_logprob_delta_before_divergence'])} |"
            )
    out += [
        "",
        "Prefill and decode activity per inactive request (steps, first "
        "token counts, op rows):",
        "",
    ]
    for rid, e in ina["requests"].items():
        for n, a in e["activity"].items():
            if a is None:
                continue
            out.append(
                f"- {rid} {n}: prefill {a['prefill']['tokens_first']} "
                f"(max {a['prefill']['max_requests_in_step']} req/step), decode "
                f"{a['decode']['steps']} steps, op "
                f"{[o['rows'] for o in a['prefill_op_records']]}"
            )
    out += [
        "",
        "## Direct prompts up to the chunk size (prompt logprobs)",
        "",
        "| Prompt | Comparison | Positions differing | First | Max delta |",
        "|---|---|---|---|---|",
    ]
    for rid, e in d["direct_inactive"].items():
        for k, v in e.items():
            if k == "prompt_len":
                continue
            out.append(
                f"| {rid} | {k} | {v['prompt_token_positions_differing']}"
                f"/{v['positions']} | {position(v['first_differing_position'])} "
                f"| {fmt(v['max_abs_delta'])} |"
            )
    gen = d["generation"]
    out += [
        "",
        "## PDD generation, active and concurrent sets",
        "",
        f"Active sequential sets: {gen['active_sequential_sets']}",
        "",
    ]
    for key, v in gen.items():
        if key == "active_sequential_sets":
            continue
        unavailable = sum(not x["gap_ref_available"] for x in v["divergences"])
        largest = [
            (round(x["delta"], 6), x["id"], x["position"])
            for x in v["largest_deltas"][:3]
        ]
        out.append(
            f"- {key}: {len(v['divergences'])} divergences in {v['requests']} "
            f"requests ({unavailable} with the reference gap unavailable); "
            f"largest deltas {largest}"
        )
    blocks = {
        **d["direct_active"],
        "control (direct-off D1 vs D1c)": d["direct_control"],
    }
    for key, a in blocks.items():
        out += [
            "",
            f"## Direct prompts above the chunk size, {key}",
            "",
            "| Region | Positions | Nonzero | Mean | P99 | Max |",
            "|---|---|---|---|---|---|",
        ]
        for reg, v in {"all": a["all"], **a["by_region"]}.items():
            if not v.get("positions"):
                continue
            out.append(
                f"| {reg} | {v['positions']} | {v['nonzero']} | {fmt(v['mean'])} "
                f"| {fmt(v['p99'])} | {fmt(v['max'])} |"
            )
        fl = a["flips"]
        largest_gap = (
            "none (no flips)" if not fl["count"] else fmt(fl["max_measured_gap_ref"])
        )
        out += [
            "",
            f"Top-1 flips: {fl['count']}, by gap class {fl['by_gap_class']}, "
            f"largest measured gap {largest_gap}. "
            "`unavailable` means E1's top-1 is absent from the reference's "
            "recorded top-5 plus prompt token; the analyzer stores that gap as "
            "infinity (DBL_MAX in jq). `tie_in_ref` means both tokens have the "
            "same rank, so the same logprob, in the reference.",
            "",
        ]
        for x in a["largest"][:3]:
            out.append(
                f"- largest: {x['id']} pos {x['pos']} delta {fmt(x['delta'])} "
                f"ref {x['ref']} other {x['other']} at {x['location']}"
            )
    grid = d["bf16_grid"]
    out += [
        "",
        "## BF16 logit grid",
        "",
        f"{grid['on_2^-7_grid']}/{grid['differences']} differences between "
        f"recorded logprobs at one position are multiples of 2^-7 within "
        f"{grid['tolerance']} (fraction {fmt(grid['fraction'])}).",
    ]
    if d.get("caches") is not None:
        out += [
            "",
            "## Compile caches",
            "",
            f"Present: {d['caches']['present']}; counts: "
            f"{json.dumps(d['caches']['counts'])}. Observation only: a "
            "differing entry shows two compilations chose differently, not "
            "that the kernel caused any output difference.",
            "",
        ]
        for pair, v in d["caches"]["pairs"].items():
            out.append(
                f"- {pair}: graph files identical {v['graph_files_identical']}; "
                f"Inductor best configs common {v['best_configs_common']}, "
                f"differing {v['best_configs_differing']}"
            )
    if d.get("eager_reference") is not None:
        out += [
            "",
            "## Eager job reference",
            "",
            f"`{json.dumps(d['eager_reference'], default=str)}`",
        ]
    it = d["interpretation"]
    out += [
        "",
        "## Interpretation: hypotheses, not findings",
        "",
        f"Status: {it['status']}. The sections above are observations from "
        "the recorded files.",
        "",
    ]
    out += [f"- {k}: {v}" for k, v in it["hypotheses"].items()]
    out += ["", "Limits:", ""] + [f"- {x}" for x in it["limits"]]
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--eager-analysis", type=Path)
    parser.add_argument("--compare-caches", action="store_true")
    args = parser.parse_args()
    result, out_dir = args.result.resolve(), args.output_dir.resolve()
    if out_dir == result or result in out_dir.parents:
        print("refusing: --output-dir must be outside the result directory")
        return 2
    sessions, problems = {}, []
    for name in cc.SESSION_SPEC:
        try:
            sessions[name] = cc.load(result, name)
        except Exception as e:
            problems.append(f"{name}: {type(e).__name__}: {e}")
    if problems:
        print("cannot load sessions:", problems)
        return 2
    d = {
        "result": str(result),
        "analysis": failed_gates(result),
        "sessions": {n: session_overview(x) for n, x in sessions.items()},
        "exec_differences_op_on": exec_differences(sessions["op"], sessions["on"]),
        "inactive": inactive_report(sessions),
        "generation": generation_report(sessions),
        "direct_inactive": direct_inactive(sessions),
        "direct_active": {
            f"{a} vs {b}": direct_active(sessions, a, b)
            for a, b in (
                ("direct-off", "direct-on"),
                ("direct-op", "direct-on"),
                ("direct-off", "direct-op"),
            )
        },
        "direct_control": None,
        "bf16_grid": bf16_grid(sessions),
        "caches": compare_caches(result) if args.compare_caches else None,
        "interpretation": INTERPRETATION,
        "eager_reference": (
            eager_reference(args.eager_analysis) if args.eager_analysis else None
        ),
    }
    ctl = {
        **sessions["direct-off"],
        "sets": {"D1": sessions["direct-off"]["sets"]["D1c"]},
    }
    ctl_sessions = {**sessions, "direct-ctl": ctl}
    d["direct_control"] = direct_active(ctl_sessions, "direct-off", "direct-ctl")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "diagnosis.json").write_text(json.dumps(d, indent=1, default=str))
    report = markdown(d)
    (out_dir / "report.md").write_text(report)
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
