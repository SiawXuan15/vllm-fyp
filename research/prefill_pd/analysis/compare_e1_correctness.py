# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Evaluate the prespecified E1 full-model PDD correctness gates.

Reads one validate-e1-pdd result directory containing the sessions
``off-a``, ``off-b``, ``on``, ``ctrl`` (PDD) and ``direct-off``,
``direct-on`` (prefill worker only). Each session holds ``client.json``,
``meta.json``, ``probe/<role>-<pid>.jsonl`` and server logs. Writes
``analysis.json`` and exits nonzero unless every gate passes. Status is
``incomplete`` when any required session, set, request, probe record or the
job's ``sessions.json`` completion record is missing; nothing is compared on
partial data. Thresholds are fixed here before the GPU run and must not be
tuned after observing E1 results.

``meta.json`` ``config.exec_mode`` selects the execution mode; it is absent
(eager) in every result produced before the mixed mode existed, and eager
analysis is unchanged. In ``mixed`` mode (eager prefill, compiled decode) the
decoder has no per-layer module records, so its batch shapes come from the
probe's scheduler-step records, and an ``exec_mode`` gate per session checks
the execution mode each worker actually resolved (exec record) and its startup
log evidence (torch.compile or cache load and CUDA-graph capture on the
decoder only). A ``research_proxy`` gate per PDD session checks the proxy's
``PD_PROXY_CONFIG`` line for the corrected 2 s keep-alive expiry. CUDA-graph
runtime modes logged by ``--cudagraph-metrics`` are report-only, because the
tables appear only at vLLM's stats-logging interval.
"""

import argparse
import contextlib
import json
import math
import statistics
import sys
from pathlib import Path

import regex as re

# Provisional engineering acceptance thresholds, fixed before the GPU run and
# not to be tuned after E1 results are seen. They are not BF16 guarantees.
# RATIO follows the 2x form of FlashAttention's accuracy test. FLOOR_NAT is
# half a BF16 spacing for logits in [16, 32), used only as a lower bound on
# the control so a zero control cannot demand bitwise equality.
RATIO = 2.0
FLOOR_NAT = 1.0 / 16
DIVERGENCE_SLACK = 1
PDD_SEQ_SETS = ("S1", "S2", "S3", "S4")
PDD_CONC_SETS = ("S3c", "S4c", "S5")
EXERCISED_PDD_SETS = ("S2", "S3", "S4")
NIXL_ZERO_COUNTERS = (
    "vllm:nixl_num_failed_transfers_total",
    "vllm:nixl_num_failed_notifications_total",
    "vllm:nixl_num_kv_expired_reqs_total",
    "vllm:nixl_num_notifications_after_expiry_total",
)
NIXL_REPORTED = (
    "vllm:nixl_bytes_transferred_sum",
    "vllm:nixl_bytes_transferred_count",
    "vllm:nixl_xfer_time_seconds_count",
    "vllm:nixl_xfer_time_seconds_sum",
)
PDD_SESSIONS = ("off-a", "off-b", "on", "ctrl")
DIRECT_SESSIONS = ("direct-off", "direct-on")
PDD_SETS = ("warmup", "S1", "S2", "S3", "S3c", "S4", "S4c", "S5")
# Session -> (kind, plan, E1 enabled on the producer, plan set names).
SESSION_SPEC = {
    "off-a": ("pdd", "pdd", False, PDD_SETS),
    "on": ("pdd", "pdd", True, PDD_SETS),
    "off-b": ("pdd", "pdd", False, PDD_SETS),
    "ctrl": ("pdd", "pdd-control", False, PDD_SETS),
    "direct-off": ("direct", "direct", False, ("warmup", "D1", "D1r", "D1c")),
    "direct-on": ("direct", "direct", True, ("warmup", "D1", "D1r", "D1c")),
}
# Decoder counters that must have identical per-set deltas (and zero
# preemptions on both workers) before transferred bytes are required equal.
TRANSFER_EVIDENCE = (
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:external_prefix_cache_queries_total",
    "vllm:external_prefix_cache_hits_total",
)
PREEMPTIONS = "vllm:num_preemptions_total"
# Log line prefix -> (key, unit following the number).
LOG_VALUES = {
    "GPU KV cache size: ": ("gpu_kv_cache_tokens", " tokens"),
    "Available KV cache memory: ": ("available_kv_cache_gib", " GiB"),
}


class Report:
    def __init__(self) -> None:
        self.gates: list[dict] = []
        self.data: dict = {}

    def gate(self, name: str, ok: bool, **detail) -> bool:
        self.gates.append({"name": name, "passed": bool(ok), **detail})
        return ok


# ---------------------------------------------------------------- loading


def load_session(root: Path, name: str) -> dict:
    d = root / name
    session = {
        "name": name,
        "client": json.loads((d / "client.json").read_text()),
        "meta": json.loads((d / "meta.json").read_text()),
        "probe": {},
        "steps": {},
        "exec": {},
        "logs": {},
        "log_text": {},
    }
    session["exec_mode"] = (session["meta"].get("config") or {}).get(
        "exec_mode", "eager"
    )
    for path in sorted((d / "probe").glob("*.jsonl")):
        role = path.name.split("-", 1)[0]
        records = session["probe"].setdefault(role, [])
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                record = json.loads(line)
                kind = record.get("kind")
                if kind is None:
                    records.append(record)
                else:
                    session[kind if kind == "exec" else "steps"].setdefault(
                        role, []
                    ).append(record)
    for group in ("probe", "steps", "exec"):
        for records in session[group].values():
            records.sort(key=lambda r: r["t0"])
    for role in ("prefill", "decode", "proxy"):
        log = d / f"{role}.log"
        if log.exists():
            text = log.read_text(errors="replace")
            session["log_text"][role] = text
            if role == "proxy":
                continue
            found = {}
            for line in text.splitlines():
                for prefix, (key, unit) in LOG_VALUES.items():
                    _, sep, rest = line.partition(prefix)
                    number = rest.split(unit, 1)[0].replace(",", "")
                    if sep and unit in rest:
                        with contextlib.suppress(ValueError):
                            found[key] = float(number)
            session["logs"][role] = found
    session["gpu_peak_mib"] = {}
    gpu_csv = d / "gpu.csv"
    if gpu_csv.exists():
        for line in gpu_csv.read_text().splitlines():
            fields = [f.strip() for f in line.split(",")]
            if len(fields) == 4 and fields[3].isdigit():
                peak = session["gpu_peak_mib"]
                peak[fields[1]] = max(peak.get(fields[1], 0), int(fields[3]))
    session["sets"] = {s["name"]: s for s in session["client"]["sets"]}
    return session


def set_forwards(session: dict, set_name: str, role: str) -> list[dict]:
    s = session["sets"][set_name]
    return [
        r
        for r in session["probe"].get(role, [])
        if s["t_start"] <= r["t0"] <= s["t_end"]
    ]


def shapes(forwards: list[dict]) -> list:
    return [r["mlp_rows"] for r in forwards]


def module_role(session: dict, role: str) -> bool:
    """Whether the role has per-layer module records (not a compiled decoder)."""
    return not (session["exec_mode"] == "mixed" and role == "decode")


def batch_shapes(session: dict, set_name: str, role: str) -> list:
    """Per-forward token counts in the set window.

    Module records give MLP rows; a compiled decoder gives the scheduled token
    count of each nonempty scheduler step instead.
    """
    if module_role(session, role):
        return shapes(set_forwards(session, set_name, role))
    s = session["sets"][set_name]
    return [
        [r["tokens"]]
        for r in session["steps"].get(role, [])
        if r["tokens"] > 0 and s["t_start"] <= r["t0"] <= s["t_end"]
    ]


def requests_by_id(session: dict, set_name: str) -> dict:
    return {r["id"]: r for r in session["sets"][set_name]["requests"]}


# ---------------------------------------------------------------- gates


def _logprob_values(r: dict):
    yield from r.get("logprobs") or []
    for top in r.get("top_logprobs") or []:
        yield from (top or {}).values()
    for pos in r.get("prompt_logprobs") or []:
        yield from (v[0] for v in (pos or {}).values())


def check_completion(rep: Report, session: dict) -> None:
    bad = []
    direct = session["meta"]["kind"] == "direct"
    for s in session["client"]["sets"]:
        for r in s["requests"]:
            problems = []
            if r.get("error"):
                problems.append(r["error"][:200])
            if direct:
                pl = r.get("prompt_logprobs")
                if pl is None or len(pl) != r["prompt_len"] or pl[0] is not None:
                    problems.append("prompt_logprobs incomplete")
            else:
                n = r["max_tokens"]
                if not r.get("done") or r.get("finish_reason") != "length":
                    problems.append(f"finish={r.get('finish_reason')}")
                if not (
                    len(r["token_ids"])
                    == len(r["logprobs"])
                    == len(r["top_logprobs"])
                    == n
                ):
                    problems.append("token or logprob count differs from max_tokens")
                tops = r["top_logprobs"]
                if any(
                    (tops[i] or {}).get(str(t)) != r["logprobs"][i]
                    for i, t in enumerate(r["token_ids"][: len(tops)])
                ):
                    problems.append("sampled token missing from its top_logprobs")
                usage = r.get("usage") or {}
                if usage.get("prompt_tokens") != r["prompt_len"]:
                    problems.append("usage.prompt_tokens differs from prompt length")
            if r.get("prompt_token_ids") is None:
                problems.append("prompt_token_ids not echoed")
            if not all(math.isfinite(v) for v in _logprob_values(r)):
                problems.append("non-finite logprob")
            if problems:
                bad.append({"set": s["name"], "id": r["id"], "problems": problems})
    rep.gate(f"{session['name']}:completion", not bad, failures=bad[:20])


def check_nixl(rep: Report, session: dict) -> None:
    per_set, missing, nonzero = {}, set(), []
    for s in session["client"]["sets"]:
        deltas = {}
        for name in NIXL_ZERO_COUNTERS + NIXL_REPORTED:
            present = [
                lbl for lbl in s["metrics_after"] if name in s["metrics_after"][lbl]
            ]
            if not present:
                if name in NIXL_ZERO_COUNTERS:
                    missing.add(name)
                continue
            deltas[name] = sum(
                s["metrics_after"][lbl][name]
                - s["metrics_before"].get(lbl, {}).get(name, 0.0)
                for lbl in present
            )
            if name in NIXL_ZERO_COUNTERS and deltas[name] != 0:
                nonzero.append(
                    {"set": s["name"], "counter": name, "delta": deltas[name]}
                )
        per_set[s["name"]] = deltas
    rep.data.setdefault("nixl", {})[session["name"]] = per_set
    rep.gate(
        f"{session['name']}:nixl_zero_failures",
        not missing and not nonzero,
        missing_counters=sorted(missing),
        nonzero=nonzero,
    )


def check_activation(rep: Report, session: dict) -> None:
    chunk = session["meta"]["prefill_chunk_size"]
    problems, layers = [], set()
    for role, expected in (("prefill", chunk), ("decode", 0)):
        expected_records = session["meta"]["kind"] == "pdd" or role == "prefill"
        if not module_role(session, role):
            if expected_records and not session["steps"].get(role):
                problems.append(f"{role}: no step records")
            if session["probe"].get(role):
                problems.append(f"{role}: module hooks ran on a compiled worker")
            continue
        records = session["probe"].get(role, [])
        if expected_records and not records:
            problems.append(f"{role}: no probe records")
        for r in records:
            layers.add(r["mlp_layers"])
            rows = r["mlp_rows"]
            if r["chunk_sizes"] != [expected] or len(rows) != 1:
                problems.append(f"{role}: chunk_sizes={r['chunk_sizes']} rows={rows}")
                continue
            if not r["mlp_order_sequential"]:
                problems.append(f"{role}: MLP order not sequential")
            active = expected > 0 and rows[0] > expected
            want = r["mlp_layers"] if active else 0
            first = r["gate_up_rows_first"] or []
            if r["chunked_calls"] != want or r["unchunked_over_limit"]:
                problems.append(f"{role}: rows={rows[0]} chunked={r['chunked_calls']}")
            if sum(first) != rows[0]:
                problems.append(f"{role}: gate_up rows {first} do not cover {rows[0]}")
            if expected and r["max_gate_up_rows"] > expected:
                problems.append(f"{role}: gate_up rows {r['max_gate_up_rows']} > C")
    if len(layers) > 1:
        problems.append(f"inconsistent MLP layer counts {sorted(layers)}")
    rep.gate(f"{session['name']}:activation", not problems, problems=problems[:20])
    if chunk:
        targets = EXERCISED_PDD_SETS if session["meta"]["kind"] == "pdd" else ("D1",)
        unexercised = [
            s
            for s in targets
            if not any(
                f["mlp_rows"][0] > chunk for f in set_forwards(session, s, "prefill")
            )
        ]
        rep.gate(f"{session['name']}:e1_exercised", not unexercised, sets=unexercised)


# Startup log evidence of compilation (fresh or from the compile cache) and of
# CUDA-graph capture, as logged by this vLLM pin at INFO level.
COMPILE_EVIDENCE = {
    "dynamo_transform": re.compile(r"Dynamo bytecode transform time"),
    "aot_loaded": re.compile(r"Directly load AOT compilation"),
    "graph_compiled": re.compile(r"Compiling a graph for compile range"),
    "graph_loaded": re.compile(r"Directly load the compiled graph"),
    "cudagraph_captured": re.compile(r"Graph capturing finished"),
}
COMPILE_ACTIVITY = re.compile(
    r"Dynamo bytecode transform|Compiling a graph|Directly load|"
    r"Capturing CUDA graphs|Graph capturing finished|[Rr]ecompil"
)
CUDAGRAPH_ROW = re.compile(
    r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([A-Z_]+)\s*\|\s*(\d+)\s*\|\s*$",
    re.M,
)
PROXY_CONFIG = "PD_PROXY_CONFIG "
RESEARCH_PROXY_KEEPALIVE_S = 2.0


def compile_evidence(log: str) -> dict:
    """Counts of compile and capture log lines; cache cold, warm or None."""
    counts = {k: len(p.findall(log)) for k, p in COMPILE_EVIDENCE.items()}
    compiled = any(
        counts[k]
        for k in ("dynamo_transform", "aot_loaded", "graph_compiled", "graph_loaded")
    )
    if counts["graph_compiled"]:
        cache = "cold"
    elif counts["graph_loaded"] or counts["aot_loaded"]:
        cache = "warm"
    else:
        cache = None
    return {
        **counts,
        "compiled": compiled,
        "cudagraphs_captured": counts["cudagraph_captured"] > 0,
        "compile_cache": cache,
    }


def cudagraph_runtime(log: str) -> dict | None:
    """Batches by CUDA-graph runtime mode from --cudagraph-metrics tables."""
    rows = CUDAGRAPH_ROW.findall(log)
    if not rows:
        return None
    by_mode: dict[str, int] = {}
    for _unpadded, _padded, _paddings, mode, count in rows:
        by_mode[mode] = by_mode.get(mode, 0) + int(count)
    total = sum(by_mode.values())
    return {
        "batches": total,
        "batches_by_runtime_mode": by_mode,
        "graph_replay_fraction": (total - by_mode.get("NONE", 0)) / total,
    }


def proxy_keepalive(log: str) -> float | None:
    for line in log.splitlines():
        if line.startswith(PROXY_CONFIG):
            with contextlib.suppress(ValueError, AttributeError):
                return json.loads(line[len(PROXY_CONFIG) :]).get("keepalive_expiry_s")
    return None


EXPECTED_EXEC = {
    "prefill": {"enforce_eager": True, "compiled": False},
    "decode": {"enforce_eager": False, "compiled": True},
}


def check_exec_mode(rep: Report, session: dict) -> None:
    """Mixed mode only: each worker resolved the intended execution mode."""
    chunk = session["meta"]["prefill_chunk_size"]
    roles = ("prefill", "decode") if session["meta"]["kind"] == "pdd" else ("prefill",)
    problems, seen = [], {}
    for role in roles:
        records = session["exec"].get(role, [])
        if not records:
            problems.append(f"{role}: no exec record")
            continue
        want = EXPECTED_EXEC[role]
        want_chunk = chunk if role == "prefill" else 0
        for r in records:
            compiled = r["compilation_mode"] != "NONE" and r["cudagraph_mode"] != "NONE"
            uncompiled = (
                r["compilation_mode"] == "NONE" and r["cudagraph_mode"] == "NONE"
            )
            if r["enforce_eager"] != want["enforce_eager"]:
                problems.append(f"{role}: enforce_eager={r['enforce_eager']}")
            if not (compiled if want["compiled"] else uncompiled):
                problems.append(
                    f"{role}: compilation={r['compilation_mode']} "
                    f"cudagraph={r['cudagraph_mode']}"
                )
            if r["hybrid_prefill_chunk_size"] != want_chunk:
                problems.append(f"{role}: chunk={r['hybrid_prefill_chunk_size']}")
        seen[role] = records[0]
        log = session["log_text"].get(role)
        if log is None:
            problems.append(f"{role}: no server log")
            continue
        ev = compile_evidence(log)
        if want["compiled"] and not (ev["compiled"] and ev["cudagraphs_captured"]):
            problems.append(f"{role}: log shows no compilation or CUDA-graph capture")
        if not want["compiled"] and (ev["compiled"] or ev["cudagraphs_captured"]):
            problems.append(f"{role}: eager worker logged compilation or capture")
        rep.data.setdefault("compile_evidence", {}).setdefault(session["name"], {})[
            role
        ] = ev
        rep.data.setdefault("cudagraph_runtime", {}).setdefault(session["name"], {})[
            role
        ] = cudagraph_runtime(log)
    rep.data.setdefault("exec_records", {})[session["name"]] = seen
    rep.gate(f"{session['name']}:exec_mode", not problems, problems=problems[:20])


def check_research_proxy(rep: Report, session: dict) -> None:
    """Mixed mode, PDD sessions: the corrected research proxy (2 s keep-alive)."""
    found = proxy_keepalive(session["log_text"].get("proxy") or "")
    rep.gate(
        f"{session['name']}:research_proxy",
        found == RESEARCH_PROXY_KEEPALIVE_S,
        keepalive_expiry_s=found,
        expected=RESEARCH_PROXY_KEEPALIVE_S,
    )


def report_step_consistency(rep: Report, session: dict) -> None:
    """Mixed mode, report-only: eager prefill steps match its MLP forwards."""
    steps = [r["tokens"] for r in session["steps"].get("prefill", []) if r["tokens"]]
    mlp = [
        r["mlp_rows"][0] for r in session["probe"].get("prefill", []) if r["mlp_rows"]
    ]
    rep.data.setdefault("prefill_step_consistency", {})[session["name"]] = {
        "steps": len(steps),
        "mlp_forwards": len(mlp),
        "step_tokens_in_mlp_rows_order": bool(steps) and _subsequence(steps, mlp),
    }


def _subsequence(needle: list, hay: list) -> bool:
    """Every step appears as a forward, in order (profiling adds forwards)."""
    it = iter(hay)
    return all(any(x == y for y in it) for x in needle)


def outputs_identical(a: dict, b: dict, keys: tuple) -> list[str]:
    return [k for k in keys if a.get(k) != b.get(k)]


def check_exact(rep: Report, name: str, x: dict, y: dict, sets, roles, keys) -> None:
    diffs = []
    for s in sets:
        for role in roles:
            if batch_shapes(x, s, role) != batch_shapes(y, s, role):
                diffs.append({"set": s, "batch_shapes_differ": role})
        rx, ry = requests_by_id(x, s), requests_by_id(y, s)
        for rid in rx:
            fields = outputs_identical(rx[rid], ry.get(rid, {}), keys)
            if fields:
                diffs.append({"set": s, "id": rid, "fields": fields})
    rep.gate(name, not diffs, differences=diffs[:30])


# ---------------------------------------------------------------- numerics


def _gap(top: dict, chosen: int, rival: int) -> float:
    if str(chosen) in top and str(rival) in top:
        return top[str(chosen)] - top[str(rival)]
    return math.inf


def compare_generation(ref: dict, other: dict) -> dict:
    """Upstream first-divergence rule plus the shift and gap measurements."""
    ids_r, ids_o = ref["token_ids"], other["token_ids"]
    k = next((i for i, (a, b) in enumerate(zip(ids_r, ids_o)) if a != b), None)
    end = len(ids_r) if k is None else k
    deltas = [abs(ref["logprobs"][i] - other["logprobs"][i]) for i in range(end)]
    out = {"first_divergence": k, "deltas": deltas}
    if k is not None:
        a, b = ids_r[k], ids_o[k]
        top_r, top_o = ref["top_logprobs"][k] or {}, other["top_logprobs"][k] or {}
        out["cross_top5"] = str(b) in top_r and str(a) in top_o
        out["gap_ref"] = _gap(top_r, a, b)
        out["gap_other"] = _gap(top_o, b, a)
    return out


def _mean_max(values: list[float]) -> tuple[float, float]:
    """Fail closed: any NaN or infinity makes both statistics infinite."""
    if not all(math.isfinite(v) for v in values):
        return math.inf, math.inf
    return (statistics.fmean(values) if values else 0.0), max(values, default=0.0)


def summarize(comparisons: list[dict]) -> dict:
    deltas = [d for c in comparisons for d in c["deltas"]]
    divs = [c for c in comparisons if c["first_divergence"] is not None]
    mean, peak = _mean_max(deltas)
    return {
        "requests": len(comparisons),
        "divergences": len(divs),
        "divergence_positions": [c["first_divergence"] for c in divs],
        "mean_abs_delta": mean,
        "max_abs_delta": peak,
        "compared_positions": len(deltas),
        "cross_top5_failures": sum(not c["cross_top5"] for c in divs),
        "max_gap_ref": max((c["gap_ref"] for c in divs), default=0.0),
        "gaps": [[c["gap_ref"], c["gap_other"]] for c in divs],
    }


def pair(ref: dict, other: dict, sets) -> list[dict]:
    out = []
    for s in sets:
        ro = requests_by_id(other, s)
        for rid, r in requests_by_id(ref, s).items():
            if rid in ro:
                out.append(compare_generation(r, ro[rid]))
    return out


def limit(control: float) -> float:
    return RATIO * max(control, FLOOR_NAT)


def check_generation(rep: Report, off: dict, on: dict, ctrl: dict, off_b: dict) -> None:
    chunk = on["meta"]["prefill_chunk_size"]
    active = [
        s
        for s in PDD_SEQ_SETS
        if any(f["mlp_rows"][0] > chunk for f in set_forwards(on, s, "prefill"))
    ]
    e1 = summarize(pair(off, on, active))
    ctl = summarize(pair(off, ctrl, active))
    conc_e1 = summarize(pair(off, on, PDD_CONC_SETS))
    rep.data["generation"] = {
        "active_sequential_sets": active,
        "e1_vs_off": e1,
        "control_vs_off": ctl,
        "concurrent_e1_vs_off": conc_e1,
        "concurrent_off_b_vs_off": summarize(pair(off, off_b, PDD_CONC_SETS)),
        "concurrent_control_vs_off": summarize(pair(off, ctrl, PDD_CONC_SETS)),
    }
    tie = limit(ctl["max_abs_delta"])
    rep.gate(
        "generation:cross_top5_at_divergence",
        e1["cross_top5_failures"] == 0 and conc_e1["cross_top5_failures"] == 0,
    )
    rep.gate(
        "generation:divergence_count",
        e1["divergences"] <= RATIO * ctl["divergences"] + DIVERGENCE_SLACK,
        e1=e1["divergences"],
        control=ctl["divergences"],
    )
    rep.gate(
        "generation:mean_logprob_shift",
        e1["mean_abs_delta"] <= limit(ctl["mean_abs_delta"]),
        e1=e1["mean_abs_delta"],
        limit=limit(ctl["mean_abs_delta"]),
    )
    rep.gate(
        "generation:max_logprob_shift",
        e1["max_abs_delta"] <= tie,
        e1=e1["max_abs_delta"],
        limit=tie,
    )
    rep.gate(
        "generation:divergences_are_near_ties",
        max(e1["max_gap_ref"], conc_e1["max_gap_ref"]) <= tie,
        max_gap=max(e1["max_gap_ref"], conc_e1["max_gap_ref"]),
        limit=tie,
    )


def _position_stats(prompt: list[int], ref: list, other: list) -> list[dict]:
    rows = []
    for i in range(1, len(prompt)):
        pr, po = ref[i], other[i]
        tok = str(prompt[i])
        top_r = {t: v for t, v in pr.items() if v[1] <= 5}
        top_o = {t: v for t, v in po.items() if v[1] <= 5}
        first_r = min(pr, key=lambda t: pr[t][1])
        first_o = min(po, key=lambda t: po[t][1])
        flip = first_r != first_o
        gap = None
        if flip:
            gap = pr[first_r][0] - pr[first_o][0] if first_o in pr else math.inf
        rows.append(
            {
                "pos": i,
                "delta": abs(pr[tok][0] - po[tok][0]),
                "top1_flip": flip,
                "gap_ref": gap,
                "top5_mismatch": set(top_r) != set(top_o),
            }
        )
    return rows


def _region(token: int, forwards_rows: list[int], chunk: int) -> str:
    offset = 0
    for n in forwards_rows:
        if token < offset + n:
            if n <= chunk:
                return "unchunked"
            return (
                "full_chunk" if token - offset < (n // chunk) * chunk else "remainder"
            )
        offset += n
    return "unknown"


def _direct_summary(rows: list[dict]) -> dict:
    deltas = [r["delta"] for r in rows]
    mean, peak = _mean_max(deltas)
    if math.isfinite(peak) and deltas:
        deltas.sort()
        p99 = deltas[math.ceil(0.99 * len(deltas)) - 1]
    else:
        p99 = peak
    flips = [r for r in rows if r["top1_flip"]]
    return {
        "positions": len(rows),
        "mean_abs_delta": mean,
        "p99_abs_delta": p99,
        "max_abs_delta": peak,
        "top1_flips": len(flips),
        "top1_flip_rate": len(flips) / len(rows) if rows else 0.0,
        "max_flip_gap_ref": max((r["gap_ref"] for r in flips), default=0.0),
        "top5_mismatch_rate": (
            sum(r["top5_mismatch"] for r in rows) / len(rows) if rows else 0.0
        ),
    }


def request_forward_rows(session: dict, set_name: str) -> dict:
    """Map each sequential direct request to the forward row counts it used."""
    forwards = set_forwards(session, set_name, "prefill")
    out = {}
    for r in session["sets"][set_name]["requests"]:
        rows = [
            f["mlp_rows"][0] for f in forwards if r["t_send"] <= f["t0"] <= r["t_end"]
        ]
        out[r["id"]] = rows
    return out


def check_direct(rep: Report, off: dict, on: dict) -> None:
    chunk = on["meta"]["prefill_chunk_size"]
    ref = requests_by_id(off, "D1")
    e1_rows, ctl_rows, inactive_diffs, regions = [], [], [], {}
    fwd_on = request_forward_rows(on, "D1")
    for rid, r in requests_by_id(on, "D1").items():
        base = ref[rid]
        prompt = base["prompt_token_ids"]
        if r["prompt_len"] <= chunk:
            if r["prompt_logprobs"] != base["prompt_logprobs"]:
                inactive_diffs.append(rid)
            continue
        stats = _position_stats(prompt, base["prompt_logprobs"], r["prompt_logprobs"])
        e1_rows.extend(stats)
        for st in stats:
            reg = _region(st["pos"] - 1, fwd_on[rid], chunk)
            regions.setdefault(reg, []).append(st)
        c = requests_by_id(off, "D1c")[rid]
        ctl_rows.extend(
            _position_stats(prompt, base["prompt_logprobs"], c["prompt_logprobs"])
        )
    e1, ctl = _direct_summary(e1_rows), _direct_summary(ctl_rows)
    rep.data["prompt_logprobs"] = {
        "e1_vs_off": e1,
        "control_vs_off": ctl,
        "e1_by_region": {k: _direct_summary(v) for k, v in sorted(regions.items())},
        "upstream_strict_topk_equal": e1["top5_mismatch_rate"] == 0,
    }
    rep.gate(
        "prompt_logprobs:inactive_bitwise_equal", not inactive_diffs, ids=inactive_diffs
    )
    rep.gate("prompt_logprobs:e1_compared", e1["positions"] > 0)
    for metric in ("mean_abs_delta", "p99_abs_delta", "max_abs_delta"):
        rep.gate(
            f"prompt_logprobs:{metric}",
            e1[metric] <= limit(ctl[metric]),
            e1=e1[metric],
            limit=limit(ctl[metric]),
        )
    tie = limit(ctl["max_abs_delta"])
    rep.gate(
        "prompt_logprobs:top1_flips_are_near_ties",
        e1["max_flip_gap_ref"] <= tie,
        max_gap=e1["max_flip_gap_ref"],
        limit=tie,
    )


def _delta(session: dict, set_name: str, label: str, name: str) -> float | None:
    st = session["sets"][set_name]
    after = st["metrics_after"].get(label, {})
    if name not in after:
        return None
    return after[name] - st["metrics_before"].get(label, {}).get(name, 0.0)


def transfer_conditions(off: dict, on: dict, set_name: str) -> list[str]:
    """Reasons the set's transfer conditions are not shown to be identical.

    Equal decoder KV capacity alone is not accepted: decoder cache residency
    must also be evidenced by identical decoder forward shapes, identical
    local and external prefix-cache query/hit deltas, and no preemption.
    """
    reasons = []
    kv = [x["logs"].get("decode", {}).get("gpu_kv_cache_tokens") for x in (off, on)]
    if kv[0] is None or kv[0] != kv[1]:
        reasons.append(f"decoder KV capacity {kv}")
    if batch_shapes(off, set_name, "decode") != batch_shapes(on, set_name, "decode"):
        reasons.append("decoder forward shapes differ")
    for name in TRANSFER_EVIDENCE:
        d = [_delta(x, set_name, "decode", name) for x in (off, on)]
        if d[0] is None or d[0] != d[1]:
            reasons.append(f"{name} deltas {d}")
    for label in ("prefill", "decode"):
        d = [_delta(x, set_name, label, PREEMPTIONS) for x in (off, on)]
        if d != [0.0, 0.0]:
            reasons.append(f"{label} preemptions {d}")
    return reasons


def report_transfer_volume(rep: Report, off: dict, on: dict) -> None:
    rows, gated, diffs = {}, [], []
    for st in PDD_SEQ_SETS:
        reasons = transfer_conditions(off, on, st)
        values = {
            name: [rep.data["nixl"][x].get(st, {}).get(name) for x in ("off-a", "on")]
            for name in (
                "vllm:nixl_bytes_transferred_sum",
                "vllm:nixl_xfer_time_seconds_count",
            )
        }
        rows[st] = {"values_off_on": values, "not_matched_because": reasons}
        if not reasons:
            gated.append(st)
            if any(v[0] is None or v[0] != v[1] for v in values.values()):
                diffs.append(st)
    rep.data["transfer_volume"] = rows
    if gated:
        rep.gate("nixl:matched_sets_bytes_equal", not diffs, gated=gated, sets=diffs)


def indicative(session: dict) -> dict:
    out = {"kv": session["logs"], "sets": {}}
    for s in session["client"]["sets"]:
        ttft, tpot = [], []
        for r in s["requests"]:
            if "t_first" in r:
                ttft.append(r["t_first"] - r["t_send"])
                n = len(r.get("token_ids") or [])
                if n > 1:
                    tpot.append((r["t_last"] - r["t_first"]) / (n - 1))
        out["sets"][s["name"]] = {
            "median_ttft_s": statistics.median(ttft) if ttft else None,
            "median_tpot_s": statistics.median(tpot) if tpot else None,
        }
    out["peak_gpu_memory_mib"] = session["gpu_peak_mib"]
    return out


def check_complete(rep: Report, root: Path) -> dict | None:
    """Return loaded sessions only if every required session is complete."""
    status_path = root / "sessions.json"
    job = json.loads(status_path.read_text()) if status_path.exists() else {}
    unfinished = [n for n in SESSION_SPEC if job.get(n) != "completed"]
    rep.gate("complete:job_sessions", not unfinished, unfinished=unfinished, job=job)
    manifest_path = root / "prompts.json"
    if not manifest_path.exists():
        rep.gate("complete:prompt_manifest", False)
        return None
    manifest = json.loads(manifest_path.read_text())
    sessions, problems = {}, []
    for name, (kind, plan, enabled, set_names) in SESSION_SPEC.items():
        try:
            x = load_session(root, name)
        except Exception as e:
            problems.append(f"{name}: {type(e).__name__}: {e}")
            continue
        meta, client = x["meta"], x["client"]
        if (meta.get("kind"), meta.get("plan"), client.get("plan")) != (
            kind,
            plan,
            plan,
        ) or (meta.get("prefill_chunk_size", 0) > 0) != enabled:
            problems.append(f"{name}: kind, plan or chunk size differs from spec")
        roles = ("prefill", "decode") if kind == "pdd" else ("prefill",)
        missing_probe = [
            r
            for r in roles
            if not (x["probe"] if module_role(x, r) else x["steps"]).get(r)
        ]
        if missing_probe:
            problems.append(f"{name}: no probe records for {missing_probe}")
        if x["exec_mode"] == "mixed":
            missing_exec = [r for r in roles if not x["exec"].get(r)]
            if missing_exec:
                problems.append(f"{name}: no exec records for {missing_exec}")
        got_sets = [st["name"] for st in client["sets"]]
        if got_sets != list(set_names):
            problems.append(f"{name}: sets {got_sets}")
        for st in client["sets"]:
            want = [
                r["id"] for r in manifest["sets"].get(_manifest_set(st["name"]), [])
            ]
            if [r["id"] for r in st["requests"]] != want:
                problems.append(f"{name}/{st['name']}: requests differ from manifest")
        if client.get("manifest_sha256") != manifest.get("sha256"):
            problems.append(f"{name}: manifest digest differs from prompts.json")
        sessions[name] = x
    rep.gate("complete:sessions_and_sets", not problems, problems=problems[:30])
    return sessions if not problems and not unfinished else None


def _manifest_set(name: str) -> str:
    return "D1" if name.startswith("D1") else name


def check_config(rep: Report, s: dict) -> None:
    for group in (PDD_SESSIONS, DIRECT_SESSIONS):
        configs = {
            json.dumps(s[n]["meta"].get("config"), sort_keys=True) for n in group
        }
        rep.gate(
            f"matched:config_{s[group[0]]['meta']['kind']}",
            len(configs) == 1 and "null" not in configs,
            configs=sorted(configs),
        )


def report_control_perturbation(rep: Report, s: dict) -> None:
    """Whether each control actually changed batch composition (report-only).

    If not, its variation is near zero and the FLOOR_NAT bound governs.
    """
    off, ctrl, d_off = s["off-a"], s["ctrl"], s["direct-off"]
    pdd = {
        st: {
            role: batch_shapes(off, st, role) != batch_shapes(ctrl, st, role)
            for role in ("prefill", "decode")
        }
        for st in PDD_SEQ_SETS
    }
    direct = batch_shapes(d_off, "D1", "prefill") != batch_shapes(
        d_off, "D1c", "prefill"
    )
    rep.data["control_perturbation"] = {
        "pdd_ctrl_vs_off_a_shapes_differ": pdd,
        "direct_D1c_vs_D1_shapes_differ": direct,
    }


def analyze(root: Path) -> Report:
    rep = Report()
    s = check_complete(rep, root)
    if s is None:
        rep.data["incomplete"] = True
        return rep
    check_config(rep, s)
    report_control_perturbation(rep, s)
    manifests = {x["client"]["manifest_sha256"] for x in s.values()}
    rep.gate(
        "prompt_manifest_identical", len(manifests) == 1, digests=sorted(manifests)
    )
    modes = sorted({x["exec_mode"] for x in s.values()})
    rep.data["exec_modes"] = modes
    for x in s.values():
        check_completion(rep, x)
        check_activation(rep, x)
        if x["exec_mode"] == "mixed":
            check_exec_mode(rep, x)
            report_step_consistency(rep, x)
            if x["meta"]["kind"] == "pdd":
                check_research_proxy(rep, x)
        if x["meta"]["kind"] == "pdd":
            check_nixl(rep, x)
    off, off_b, on, ctrl = (s[n] for n in PDD_SESSIONS)
    d_off, d_on = (s[n] for n in DIRECT_SESSIONS)
    gen_keys = ("token_ids", "logprobs", "top_logprobs", "prompt_token_ids")
    check_exact(
        rep,
        "repeat:off_a_vs_off_b",
        off,
        off_b,
        PDD_SEQ_SETS,
        ("prefill", "decode"),
        gen_keys,
    )
    for d in (d_off, d_on):
        check_exact(
            rep,
            f"repeat:{d['name']}_D1_vs_D1r",
            d,
            _alias(d, "D1r", "D1"),
            ("D1",),
            ("prefill",),
            ("prompt_logprobs", "prompt_token_ids"),
        )
    mismatched = [
        {"set": st, "role": role}
        for st in PDD_SEQ_SETS
        for role in ("prefill", "decode")
        if batch_shapes(off, st, role) != batch_shapes(on, st, role)
    ]
    rep.gate(
        "matched:on_vs_off_sequential_batch_shapes", not mismatched, sets=mismatched
    )
    chunk = on["meta"]["prefill_chunk_size"]
    inactive = [
        st
        for st in PDD_SEQ_SETS
        if all(
            f["mlp_rows"][0] <= chunk
            for x in (off, on)
            for f in set_forwards(x, st, "prefill")
        )
    ]
    rep.gate("inactive:sets_available", "S1" in inactive, sets=inactive)
    check_exact(
        rep, "inactive:on_vs_off_bitwise", off, on, inactive, ("prefill",), gen_keys
    )
    check_generation(rep, off, on, ctrl, off_b)
    check_direct(rep, d_off, d_on)
    report_transfer_volume(rep, off, on)
    rep.data["indicative_only"] = {n: indicative(x) for n, x in s.items()}
    return rep


def _alias(session: dict, src: str, dst: str) -> dict:
    """View ``src`` set results under the name ``dst`` for repeat comparisons."""
    view = dict(session)
    view["sets"] = dict(session["sets"])
    view["sets"][dst] = session["sets"][src]
    return view


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir")
    args = parser.parse_args()
    root = Path(args.result_dir)
    try:
        rep = analyze(root)
        error = None
    except Exception as e:  # malformed or missing inputs fail closed
        rep, error = Report(), f"{type(e).__name__}: {e}"
        rep.gate("analysis_completed", False, error=error)
    failed = [g["name"] for g in rep.gates if not g["passed"]]
    if any(n.startswith("complete:") or n == "analysis_completed" for n in failed):
        status = "incomplete"
    else:
        status = "failed" if failed else "passed"
    result = {
        "status": status,
        "failed_gates": failed,
        "constants": {
            "ratio": RATIO,
            "floor_nat": FLOOR_NAT,
            "divergence_slack": DIVERGENCE_SLACK,
        },
        "gates": rep.gates,
        "data": rep.data,
    }
    (root / "analysis.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({"status": result["status"], "failed_gates": failed}, indent=2))
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
