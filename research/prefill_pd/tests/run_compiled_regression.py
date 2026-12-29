# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501  (fault-case table keeps one case per line)
"""Local regression test of the compiled E1 correctness analyzer.

Reuses run_pdd_regression.py: the real ``correctness_pdd.py`` client runs
against ``mock_vllm_server.py`` for the eight sessions of
validate-e1-compiled.pbs, then step, exec and custom-op records and logs are
synthesized as compiled workers would leave them (no module records; op
records only for prefill steps above the 128-token capture limit; smaller
steps replayed). The analyzer must pass the clean result and fail each
injected fault with exactly the expected gates and status:

    python -I research/prefill_pd/tests/run_compiled_regression.py
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_pdd_regression as rp  # noqa: E402

CHUNK, BATCH, CAPTURE = rp.CHUNK, rp.BATCH, 128
rp.ANALYZER = rp.REPO / "research/prefill_pd/analysis/compare_e1_compiled.py"
# name, kind, chunk, plan, mock logprob shift (op equals off; on shifts >C)
rp.SESSIONS = (
    ("off-a", "pdd", 0, "pdd", 0.0),
    ("op", "pdd", 0, "pdd", 0.0),
    ("on", "pdd", CHUNK, "pdd", 0.01),
    ("off-b", "pdd", 0, "pdd", 0.0),
    ("ctrl", "pdd", 0, "pdd-control", 0.02),
    ("direct-off", "direct", 0, "direct", 0.0),
    ("direct-op", "direct", 0, "direct", 0.0),
    ("direct-on", "direct", CHUNK, "direct", 0.01),
)
IMPL = {"op": "op", "on": "op", "direct-op": "op", "direct-on": "op"}
COMPILED = {"enforce_eager": False, "compilation_mode": "VLLM_COMPILE",
            "cudagraph_mode": "FULL_AND_PIECEWISE"}  # fmt: skip
COMPILE_LOG = """INFO Dynamo bytecode transform time: 4.10 s
INFO Compiling a graph for compile range (1, 8192) takes 21.30 s
INFO Graph capturing finished in 14 secs, took 0.52 GiB
"""


def balanced(rows: int, chunk: int) -> list[int]:
    if chunk <= 0 or rows <= chunk:
        return [rows]
    count = -(-rows // chunk)
    q, r = divmod(rows, count)
    return [q + (i < r) for i in range(count)]


def op_record(t0: float, rows: int, chunk: int) -> dict:
    split = balanced(rows, chunk)
    return {"kind": "op_forward", "t0": t0, "t1": t0 + 5e-5, "calls": 32,
            "layers": 32, "order_sequential": True, "rows": [rows],
            "chunk_sizes": [chunk], "chunkings": [split],
            "max_chunk_rows": max(split), "calls_outside_op": 0}  # fmt: skip


def exec_record(t0: float, role: str, impl: str, chunk: int) -> dict:
    return {"kind": "exec", "t0": t0, **COMPILED, "hybrid_prefill_chunk_size": 0,
            "hybrid_prefill_impl": impl if role == "prefill" else "none",
            "hybrid_prefill_mode_chunk_size": chunk if role == "prefill" else 0,
            "max_cudagraph_capture_size": CAPTURE}  # fmt: skip


def synthesize(d: Path, kind: str, chunk: int, plan: str) -> None:
    """Records, logs and metadata as validate-e1-compiled.pbs leaves them."""
    name = d.name
    impl = IMPL.get(name, "none")
    client = json.loads((d / "client.json").read_text())
    (d / "probe").mkdir()
    start = client["sets"][0]["t_start"] - 10
    prefill = [exec_record(start - 10, "prefill", impl, chunk)]
    decode = [exec_record(start - 10, "decode", impl, chunk)]
    if impl == "op":
        prefill.append(op_record(start - 5, BATCH, chunk))  # profile run
        prefill += [op_record(start - 4, n, chunk) for n in (1, 8, CAPTURE)]
    steps = []
    for s in client["sets"]:
        for r in s["requests"]:
            span = r["t_end"] - r["t_send"]
            rows = [
                min(BATCH, r["prompt_len"] - o)
                for o in range(0, r["prompt_len"], BATCH)
            ]
            for i, n in enumerate(rows):
                steps.append((r["t_send"] + span * (i + 1) / (len(rows) + 2), n))
            if kind == "pdd":
                for i in range(r["max_tokens"]):
                    t = r["t_send"] + span * (i + 1) / (r["max_tokens"] + 2)
                    decode.append(rp.step_record(t, 1))
    # A worker runs one scheduler step at a time: serialize concurrent steps.
    end = 0.0
    for t, n in sorted(steps):
        t = max(t, end + 1e-6)
        prefill.append(rp.step_record(t, n))
        end = t + 1e-4
        if impl == "op" and n > CAPTURE:
            prefill.append(op_record(t + 1e-5, n, chunk))
    rp.write_jsonl(d / "probe" / "prefill-100.jsonl", prefill)
    kv = "150,016" if chunk else "141,152"
    (d / "prefill.log").write_text(
        f"INFO GPU KV cache size: {kv} tokens, x\n" + COMPILE_LOG
    )
    if kind == "pdd":
        rp.write_jsonl(d / "probe" / "decode-200.jsonl", decode)
        (d / "decode.log").write_text(
            "INFO GPU KV cache size: 141,152 tokens, Maximum concurrency 2.15x\n"
            "INFO Available KV cache memory: 17.23 GiB\n" + rp.MIXED_DECODE_LOG
        )
        (d / "proxy.log").write_text(
            'PD_PROXY_CONFIG {"keepalive_expiry_s": 2.0, "retries": 0}\n'
        )
    (d / "gpu.csv").write_text("t, 0, GPU-a, 35000\nt, 1, GPU-b, 36000\n")
    config = {"model": "/m", "dtype": "bfloat16", "max_model_len": 65536,
              "max_num_batched_tokens": BATCH, "max_num_seqs": 64,
              "gpu_memory_utilization": "0.70" if kind == "direct" else "0.90",
              "probe": True, "exec_mode": "compiled", "proxy": "research",
              "cudagraph_metrics": True}  # fmt: skip
    meta = {"kind": kind, "prefill_chunk_size": chunk, "prefill_impl": impl,
            "plan": plan, "config": config}  # fmt: skip
    (d / "meta.json").write_text(json.dumps(meta))


rp.synthesize = synthesize


def edit_records(session: str, role: str, fn):
    return rp.edit_probe(session, role, fn, all_kinds=True)


def first_large(kind: str):
    """The first record of kind above C after the first scheduler step."""

    def pick(records):
        first = min(r["t0"] for r in records if r.get("kind") == "step")
        return next(
            r
            for r in records
            if r.get("kind") == kind
            and r["t0"] > first
            and (r.get("tokens") or (r.get("rows") or [0])[0]) > CHUNK
        )

    return pick


def fixed_chunks(records):
    r = first_large("op_forward")(records)
    n = r["rows"][0]
    r["chunkings"] = [[min(CHUNK, n - o) for o in range(0, n, CHUNK)]]


def drop_large_op(records):
    records.remove(first_large("op_forward")(records))


def wrong_rows(records):
    first_large("op_forward")(records)["rows"] = [BATCH]


def off_gets_op(records):
    records.append(op_record(records[-1]["t0"] + 1e-5, 5000, 0))


def capture_512(records):
    next(r for r in records if r["kind"] == "exec")["max_cudagraph_capture_size"] = 512


def prefill_eager(records):
    r = next(r for r in records if r["kind"] == "exec")
    r.update(enforce_eager=True, compilation_mode="NONE", cudagraph_mode="NONE")


def module_record(records):
    records.append(rp.probe_record(records[-1]["t0"], 10, 0))


def shift_all(delta: float):
    def fn(client):
        for s in client["sets"]:
            for r in s["requests"]:
                if r.get("prompt_logprobs"):
                    for pos in r["prompt_logprobs"][1:]:
                        for v in pos.values():
                            v[0] -= delta
                if r.get("logprobs"):
                    r["logprobs"] = [x - delta for x in r["logprobs"]]
                    for top in r["top_logprobs"]:
                        for k in top:
                            top[k] -= delta

    return fn


def not_completed(d: Path):
    status = json.loads((d / "sessions.json").read_text())
    status["op"] = "failed"
    (d / "sessions.json").write_text(json.dumps(status))


def drop_kind(kind: str):
    def fn(records):
        records[:] = [r for r in records if r.get("kind") != kind]

    return fn


def delete(rel: str):
    def apply(d: Path) -> None:
        (d / rel).unlink()

    return apply


CASES = [
    (
        "fixed_not_balanced_chunks",
        edit_records("on", "prefill", fixed_chunks),
        {"on:activation"},
        "failed",
    ),
    (
        "missing_op_record_large_step",
        edit_records("on", "prefill", drop_large_op),
        {"on:activation"},
        "failed",
    ),
    (
        "op_rows_differ_from_step",
        edit_records("direct-on", "prefill", wrong_rows),
        {"direct-on:activation"},
        "failed",
    ),
    (
        "op_ran_in_off_arm",
        edit_records("off-a", "prefill", off_gets_op),
        {"off-a:activation"},
        "failed",
    ),
    (
        "capture_limit_not_128",
        edit_records("op", "decode", capture_512),
        {"op:exec_mode"},
        "failed",
    ),
    (
        "prefill_not_compiled",
        edit_records("on", "prefill", prefill_eager),
        {"on:exec_mode"},
        "failed",
    ),
    (
        "module_hooks_on_compiled_prefill",
        edit_records("op", "prefill", module_record),
        {"op:exec_mode"},
        "failed",
    ),
    (
        "prefill_log_no_compile",
        rp.replace_log(
            "direct-op", "prefill", "INFO GPU KV cache size: 141,152 tokens, x\n"
        ),
        {"direct-op:exec_mode"},
        "failed",
    ),
    (
        "proxy_keepalive_5s",
        rp.replace_log("on", "proxy", 'PD_PROXY_CONFIG {"keepalive_expiry_s": 5.0}\n'),
        {"on:research_proxy"},
        "failed",
    ),
    ("op_session_incomplete", not_completed, {"complete:job_sessions"}, "incomplete"),
    (
        "no_prefill_exec_record",
        edit_records("on", "prefill", drop_kind("exec")),
        {"complete:sessions_and_sets"},
        "incomplete",
    ),
    (
        "no_decode_step_records",
        edit_records("op", "decode", drop_kind("step")),
        {"complete:sessions_and_sets"},
        "incomplete",
    ),
    (
        "no_op_records_in_on_arm",
        edit_records("on", "prefill", drop_kind("op_forward")),
        {"on:activation"},
        "failed",
    ),
    (
        "no_numeric_client_results",
        delete("direct-off/client.json"),
        {"complete:sessions_and_sets"},
        "incomplete",
    ),
    (
        "no_prompt_manifest",
        delete("prompts.json"),
        {"complete:prompt_manifest"},
        "incomplete",
    ),
    ("no_prefill_server_log", delete("on/prefill.log"), {"on:exec_mode"}, "failed"),
]
# Faults whose exact failing gates depend on the numerical comparison; they
# must fail and include these gates.
NUMERIC_CASES = [
    (
        "inactive_on_differs_from_op",
        rp.edit_client("direct-on", shift_all(0.001)),
        {"chunk_prompt_logprobs:inactive_bitwise_equal"},
    ),
    (
        "op_shift_beyond_control",
        rp.edit_client("direct-op", shift_all(0.5)),
        {"op_prompt_logprobs:mean_abs_delta"},
    ),
]


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="e1-compiled-regression-"))
    rp.write_datasets(work)
    root = rp.build_clean_result(work)
    clean = rp.analyze(root)
    print("clean:", clean["status"], clean["failed_gates"])
    failures = int(clean["status"] != "passed")
    names = [g["name"] for g in clean["gates"]]
    for suffix, want in (
        (":exec_mode", 8),
        (":activation", 8),
        (":research_proxy", 5),
        (":e1_exercised", 2),
        (":nixl_zero_failures", 5),
    ):
        got = sum(n.endswith(suffix) for n in names)
        if got != want:
            failures += 1
            print(f"FAIL: {got} {suffix} gates, expected {want}")
    for prefix in (
        "generation:",
        "op_generation:",
        "prompt_logprobs:",
        "op_prompt_logprobs:",
        "chunk_prompt_logprobs:",
    ):
        if not any(n.startswith(prefix) for n in names):
            failures += 1
            print(f"FAIL: no {prefix} gates")
    act = clean["data"]["op_activation"]["on"]
    if not act.get("chunked") or act.get("replayed_small_steps") is None:
        failures += 1
        print(f"FAIL: on activation stats {act}")
    print(f"clean gates: {len(names)}")
    for name, mutate, expect, status in CASES:
        case = work / f"case-{name}"
        shutil.copytree(root, case)
        mutate(case)
        result = rp.analyze(case)
        got = set(result["failed_gates"])
        ok = result["status"] == status and got == expect
        failures += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {result['status']} {sorted(got)}")
        if not ok:
            print(f"    expected: {status} {sorted(expect)}")
    for name, mutate, expect in NUMERIC_CASES:
        case = work / f"case-{name}"
        shutil.copytree(root, case)
        mutate(case)
        result = rp.analyze(case)
        got = set(result["failed_gates"])
        ok = result["status"] == "failed" and expect <= got
        failures += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {result['status']} {sorted(got)}")
    print(
        f"{len(CASES) + len(NUMERIC_CASES)} cases, {failures} failures; work dir {work}"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
