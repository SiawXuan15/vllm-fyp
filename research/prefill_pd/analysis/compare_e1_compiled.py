# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Evaluate the prespecified gates of the compiled E1 PDD correctness job.

Reads one validate-e1-compiled result directory. Both workers run vLLM's
default torch.compile and CUDA graphs. Sessions:

``off-a``, ``off-b``  E1-off: no custom op (the compiled B0 model graph)
``op``                E1-op: the custom op without chunking
``on``                E1-on: the custom op with balanced chunks (C = 4096)
``ctrl``              E1-off with the batch-composition control plan
``direct-off``, ``direct-op``, ``direct-on``  prefill worker only

Numerical gates reuse compare_e1_correctness.py unchanged (thresholds, the
upstream divergence rule and the control-relative limits). Batch shapes come
from scheduler-step records, because compiled workers have no per-layer module
records. Three comparisons separate the effects:

* total E1, ``on`` vs ``off-a`` (the gates named as in the eager job);
* op boundary, ``op`` vs ``off-a`` (``op_`` prefix);
* chunking only, ``on`` vs ``op``: inactive sets and prompts must be bitwise
  equal, because both run the op body unchunked there.

Bitwise equality of inactive work against E1-off is report-only here: the op
moves the MLP out of the Inductor graph, so equality is not guaranteed.
The ``exec_mode`` gate requires both workers compiled with CUDA graphs, the
intended custom-op mode and the default CUDA-graph capture limit of the frozen
configuration (128 tokens). The ``activation`` gate checks the custom op's own
records: every scheduler step above the capture limit ran the op once per
layer at its exact token count, with ceil(n / C) balanced chunks of at most C
rows. Writes ``analysis.json``; exits nonzero unless every gate passes.
"""

import argparse
import json
import sys
from pathlib import Path

import regex as re

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_e1_correctness as base  # noqa: E402

CAPTURE_LIMIT = 128
PDD_SESSIONS = ("off-a", "off-b", "op", "on", "ctrl")
DIRECT_SESSIONS = ("direct-off", "direct-op", "direct-on")
DIRECT_SETS = ("warmup", "D1", "D1r", "D1c")
# Session -> (kind, plan, prefill impl, chunk > 0, plan set names).
SESSION_SPEC = {
    "off-a": ("pdd", "pdd", "none", False, base.PDD_SETS),
    "op": ("pdd", "pdd", "op", False, base.PDD_SETS),
    "on": ("pdd", "pdd", "op", True, base.PDD_SETS),
    "off-b": ("pdd", "pdd", "none", False, base.PDD_SETS),
    "ctrl": ("pdd", "pdd-control", "none", False, base.PDD_SETS),
    "direct-off": ("direct", "direct", "none", False, DIRECT_SETS),
    "direct-op": ("direct", "direct", "op", False, DIRECT_SETS),
    "direct-on": ("direct", "direct", "op", True, DIRECT_SETS),
}
GEN_KEYS = ("token_ids", "logprobs", "top_logprobs", "prompt_token_ids")


# TORCH_LOGS=recompiles output; report-only, since startup legitimately recompiles.
RECOMPILE = re.compile(r"Recompiling function")


def balanced(rows: int, chunk: int) -> list[int]:
    if chunk <= 0 or rows <= chunk:
        return [rows]
    count = -(-rows // chunk)
    q, r = divmod(rows, count)
    return [q + (i < r) for i in range(count)]


def load(root: Path, name: str) -> dict:
    """A base session whose step records stand in for module records."""
    x = base.load_session(root, name)
    x["ops"], steps = {}, {}
    for role, records in x["steps"].items():
        for r in records:
            if r.get("kind") == "op_forward":
                x["ops"].setdefault(role, []).append(r)
            else:
                steps.setdefault(role, []).append(r)
    x["steps"] = steps
    x["module_records"] = x["probe"]
    x["probe"] = {
        role: [
            {"t0": r["t0"], "t1": r["t1"], "mlp_rows": [r["tokens"]]}
            for r in records
            if r["tokens"] > 0
        ]
        for role, records in steps.items()
    }
    return x


def check_complete(rep: base.Report, root: Path) -> dict | None:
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
    for name, (kind, plan, impl, chunked, set_names) in SESSION_SPEC.items():
        try:
            x = load(root, name)
        except Exception as e:
            problems.append(f"{name}: {type(e).__name__}: {e}")
            continue
        meta, client = x["meta"], x["client"]
        cfg = meta.get("config") or {}
        if (
            (meta.get("kind"), meta.get("plan"), client.get("plan"))
            != (kind, plan, plan)
            or (meta.get("prefill_chunk_size", 0) > 0) != chunked
            or meta.get("prefill_impl") != impl
            or cfg.get("exec_mode") != "compiled"
        ):
            problems.append(
                f"{name}: kind, plan, impl, chunk or mode differs from spec"
            )
        roles = ("prefill", "decode") if kind == "pdd" else ("prefill",)
        for group in ("steps", "exec"):
            missing = [r for r in roles if not x[group].get(r)]
            if missing:
                problems.append(f"{name}: no {group} records for {missing}")
        got_sets = [st["name"] for st in client["sets"]]
        if got_sets != list(set_names):
            problems.append(f"{name}: sets {got_sets}")
        for st in client["sets"]:
            want = [
                r["id"]
                for r in manifest["sets"].get(base._manifest_set(st["name"]), [])
            ]
            if [r["id"] for r in st["requests"]] != want:
                problems.append(f"{name}/{st['name']}: requests differ from manifest")
        if client.get("manifest_sha256") != manifest.get("sha256"):
            problems.append(f"{name}: manifest digest differs from prompts.json")
        sessions[name] = x
    rep.gate("complete:sessions_and_sets", not problems, problems=problems[:30])
    return sessions if not problems and not unfinished else None


def check_exec_mode(rep: base.Report, x: dict) -> None:
    """Both workers compiled with CUDA graphs, the intended op mode, limit 128."""
    chunk = x["meta"]["prefill_chunk_size"]
    impl = x["meta"]["prefill_impl"]
    roles = ("prefill", "decode") if x["meta"]["kind"] == "pdd" else ("prefill",)
    problems, seen = [], {}
    for role in roles:
        records = x["exec"].get(role, [])
        if not records:
            problems.append(f"{role}: no exec record")
            continue
        want_impl = impl if role == "prefill" else "none"
        want_chunk = chunk if role == "prefill" and impl == "op" else 0
        for r in records:
            if r["enforce_eager"] or "NONE" in (
                r["compilation_mode"],
                r["cudagraph_mode"],
            ):
                problems.append(
                    f"{role}: eager={r['enforce_eager']} compilation="
                    f"{r['compilation_mode']} cudagraph={r['cudagraph_mode']}"
                )
            if (
                r.get("hybrid_prefill_impl"),
                r.get("hybrid_prefill_mode_chunk_size"),
                r["hybrid_prefill_chunk_size"],
            ) != (want_impl, want_chunk, 0):
                problems.append(
                    f"{role}: impl={r.get('hybrid_prefill_impl')} "
                    f"chunk={r.get('hybrid_prefill_mode_chunk_size')} "
                    f"eager_chunk={r['hybrid_prefill_chunk_size']}"
                )
            if r.get("max_cudagraph_capture_size") != CAPTURE_LIMIT:
                problems.append(
                    f"{role}: capture limit {r.get('max_cudagraph_capture_size')}"
                )
        seen[role] = records[0]
        log = x["log_text"].get(role)
        if log is None:
            problems.append(f"{role}: no server log")
            continue
        ev = base.compile_evidence(log)
        if not (ev["compiled"] and ev["cudagraphs_captured"]):
            problems.append(f"{role}: log shows no compilation or CUDA-graph capture")
        if x["module_records"].get(role):
            problems.append(f"{role}: module hooks ran on a compiled worker")
        rep.data.setdefault("compile_evidence", {}).setdefault(x["name"], {})[role] = ev
        rep.data.setdefault("recompiles", {}).setdefault(x["name"], {})[role] = len(
            RECOMPILE.findall(log)
        )
        rep.data.setdefault("cudagraph_runtime", {}).setdefault(x["name"], {})[role] = (
            base.cudagraph_runtime(log)
        )
    rep.data.setdefault("exec_records", {})[x["name"]] = seen
    rep.gate(f"{x['name']}:exec_mode", not problems, problems=problems[:20])


def check_activation(rep: base.Report, x: dict) -> None:
    """Custom-op records match every scheduler step above the capture limit."""
    chunk = x["meta"]["prefill_chunk_size"]
    impl = x["meta"]["prefill_impl"]
    problems, layers, replayed, stats = [], set(), 0, {"steps": 0, "chunked": 0}
    if x["ops"].get("decode"):
        problems.append("decode: custom op ran on the decoder")
    ops = x["ops"].get("prefill", [])
    steps = [s for s in x["steps"].get("prefill", []) if s["tokens"] > 0]
    if impl == "none":
        if ops:
            problems.append(f"prefill: {len(ops)} op records without the op")
    else:
        first = steps[0]["t0"] if steps else float("inf")
        stats["startup_records"] = sum(r["t0"] < first for r in ops)
        for s in steps:
            inside = [r for r in ops if s["t0"] <= r["t0"] <= s["t1"]]
            n = s["tokens"]
            if n <= CAPTURE_LIMIT and not inside:
                replayed += 1
                continue
            if len(inside) != 1:
                problems.append(f"step {n} tokens: {len(inside)} op forwards")
                continue
            r = inside[0]
            layers.add(r["layers"])
            want_rows = [n] if n > CAPTURE_LIMIT else r["rows"]
            want_chunks = [balanced(r["rows"][0], chunk)] if r["rows"] else []
            ok = (
                len(r["rows"]) == 1
                and r["rows"] == want_rows
                and r["rows"][0] >= n
                and r["order_sequential"]
                and r["calls"] == r["layers"]
                and r["calls_outside_op"] == 0
                and r["chunk_sizes"] == [chunk]
                and r["chunkings"] == want_chunks
                and (chunk == 0 or r["max_chunk_rows"] <= chunk)
            )
            if not ok:
                problems.append(
                    f"step {n}: rows={r['rows']} chunkings={r['chunkings']} "
                    f"layers={r['layers']} calls={r['calls']}"
                )
            stats["steps"] += 1
            stats["chunked"] += len(want_chunks[0]) > 1 if want_chunks else 0
        if len(layers) > 1:
            problems.append(f"inconsistent op layer counts {sorted(layers)}")
        stats["replayed_small_steps"] = replayed
        stats["layers"] = sorted(layers)
    rep.data.setdefault("op_activation", {})[x["name"]] = stats
    rep.gate(f"{x['name']}:activation", not problems, problems=problems[:20])
    if chunk:
        targets = base.EXERCISED_PDD_SETS if x["meta"]["kind"] == "pdd" else ("D1",)
        unexercised = [
            st
            for st in targets
            if not any(
                f["mlp_rows"][0] > chunk for f in base.set_forwards(x, st, "prefill")
            )
        ]
        rep.gate(f"{x['name']}:e1_exercised", not unexercised, sets=unexercised)


def prefixed(rep: base.Report, prefix: str, fn, *args, report_only=()) -> None:
    """Run a base check into a fresh report and copy its gates under prefix."""
    sub = base.Report()
    fn(sub, *args)
    for g in sub.gates:
        check = g["name"].split(":", 1)[-1]
        g = {**g, "name": f"{prefix}{g['name']}"}
        if check in report_only:
            rep.data.setdefault("report_only_gates", []).append(g)
        else:
            rep.gates.append(g)
    for key, value in sub.data.items():
        if isinstance(value, dict):
            value.pop("e1_by_region", None)
        rep.data[f"{prefix}{key}"] = value


def check_config(rep: base.Report, s: dict) -> None:
    for group in (PDD_SESSIONS, DIRECT_SESSIONS):
        configs = {
            json.dumps(s[n]["meta"].get("config"), sort_keys=True) for n in group
        }
        rep.gate(
            f"matched:config_{s[group[0]]['meta']['kind']}",
            len(configs) == 1 and "null" not in configs,
            configs=sorted(configs),
        )


def inactive_sets(sessions, chunk: int) -> list[str]:
    return [
        st
        for st in base.PDD_SEQ_SETS
        if all(
            f["mlp_rows"][0] <= chunk
            for x in sessions
            for f in base.set_forwards(x, st, "prefill")
        )
    ]


def analyze(root: Path) -> base.Report:
    rep = base.Report()
    s = check_complete(rep, root)
    if s is None:
        rep.data["incomplete"] = True
        return rep
    check_config(rep, s)
    manifests = {x["client"]["manifest_sha256"] for x in s.values()}
    rep.gate(
        "prompt_manifest_identical", len(manifests) == 1, digests=sorted(manifests)
    )
    for x in s.values():
        base.check_completion(rep, x)
        check_exec_mode(rep, x)
        check_activation(rep, x)
        if x["meta"]["kind"] == "pdd":
            base.check_research_proxy(rep, x)
            base.check_nixl(rep, x)
    off, off_b, op, on, ctrl = (s[n] for n in PDD_SESSIONS)
    d_off, d_op, d_on = (s[n] for n in DIRECT_SESSIONS)
    roles = ("prefill", "decode")
    base.check_exact(
        rep, "repeat:off_a_vs_off_b", off, off_b, base.PDD_SEQ_SETS, roles, GEN_KEYS
    )
    for d in (d_off, d_op, d_on):
        base.check_exact(
            rep,
            f"repeat:{d['name']}_D1_vs_D1r",
            d,
            base._alias(d, "D1r", "D1"),
            ("D1",),
            ("prefill",),
            ("prompt_logprobs", "prompt_token_ids"),
        )
    for other in (op, on):
        mismatched = [
            {"set": st, "role": role}
            for st in base.PDD_SEQ_SETS
            for role in roles
            if base.batch_shapes(off, st, role) != base.batch_shapes(other, st, role)
        ]
        rep.gate(
            f"matched:{other['name']}_vs_off_sequential_batch_shapes",
            not mismatched,
            sets=mismatched,
        )
    chunk = on["meta"]["prefill_chunk_size"]
    inactive = inactive_sets((off, op, on), chunk)
    rep.gate("inactive:sets_available", "S1" in inactive, sets=inactive)
    base.check_exact(
        rep, "inactive:on_vs_op_bitwise", op, on, inactive, ("prefill",), GEN_KEYS
    )
    for other in (op, on):
        sub = base.Report()
        base.check_exact(sub, "x", off, other, inactive, ("prefill",), GEN_KEYS)
        rep.data[f"inactive_{other['name']}_vs_off_bitwise"] = sub.gates[0]
    base.check_generation(rep, off, on, ctrl, off_b)
    prefixed(rep, "op_", base.check_generation, off, op, ctrl, off_b)
    prefixed(
        rep,
        "",
        base.check_direct,
        d_off,
        d_on,
        report_only=("inactive_bitwise_equal",),
    )
    # The base check treats prompts of at most the chunk size as inactive and
    # labels fixed-chunk regions (dropped here); E1-op has chunk 0, so a view
    # with chunk 1 compares every prompt.
    d_op_all = {**d_op, "meta": {**d_op["meta"], "prefill_chunk_size": 1}}
    prefixed(
        rep,
        "op_",
        base.check_direct,
        d_off,
        d_op_all,
        report_only=("inactive_bitwise_equal",),
    )
    prefixed(rep, "chunk_", base.check_direct, d_op, d_on)
    rep.data["generation_on_vs_op"] = base.summarize(
        base.pair(op, on, base.PDD_SEQ_SETS)
    )
    base.report_transfer_volume(rep, off, on)
    rep.data["indicative_only"] = {n: base.indicative(x) for n, x in s.items()}
    return rep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir")
    args = parser.parse_args()
    root = Path(args.result_dir)
    try:
        rep = analyze(root)
    except Exception as e:  # malformed or missing inputs fail closed
        rep = base.Report()
        rep.gate("analysis_completed", False, error=f"{type(e).__name__}: {e}")
    failed = [g["name"] for g in rep.gates if not g["passed"]]
    if any(n.startswith("complete:") or n == "analysis_completed" for n in failed):
        status = "incomplete"
    else:
        status = "failed" if failed else "passed"
    result = {
        "status": status,
        "failed_gates": failed,
        "gate_count": len(rep.gates),
        "constants": {
            "ratio": base.RATIO,
            "floor_nat": base.FLOOR_NAT,
            "divergence_slack": base.DIVERGENCE_SLACK,
            "capture_limit": CAPTURE_LIMIT,
        },
        "gates": rep.gates,
        "data": rep.data,
    }
    (root / "analysis.json").write_text(json.dumps(result, indent=2, default=str))
    print(json.dumps({"status": status, "failed_gates": failed}, indent=2))
    sys.exit(0 if not failed else 1)


if __name__ == "__main__":
    main()
