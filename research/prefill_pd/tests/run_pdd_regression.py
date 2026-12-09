# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501  (fault-case table keeps one case per line)
"""Local regression test of the E1 PDD correctness client and analyzer.

Runs the real ``correctness_pdd.py`` client against ``mock_vllm_server.py``
for all six sessions, synthesizes probe records inside the recorded set
windows, and checks that the analyzer passes the clean result and fails each
injected fault with exactly the expected gates and status. No GPU, vLLM
import or pytest is needed:

    python -I research/prefill_pd/tests/run_pdd_regression.py
"""

import json
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CLIENT = REPO / "research/prefill_pd/workloads/correctness_pdd.py"
ANALYZER = REPO / "research/prefill_pd/analysis/compare_e1_correctness.py"
MOCK = HERE / "mock_vllm_server.py"
PY = sys.executable
CHUNK = 4096
BATCH = 8192
SESSIONS = (
    ("off-a", "pdd", 0, "pdd", 0.0),
    ("on", "pdd", CHUNK, "pdd", 0.01),
    ("off-b", "pdd", 0, "pdd", 0.0),
    ("ctrl", "pdd", 0, "pdd-control", 0.02),
    ("direct-off", "direct", 0, "direct", 0.0),
    ("direct-on", "direct", CHUNK, "direct", 0.01),
)


def write_datasets(work: Path) -> None:
    hi = "Hi "
    wl1 = [
        {
            "id": str(u),
            "conversations": [
                {
                    "from": "human",
                    "value": f"user{u}:\n{hi * (5000 + 37 * u)}\n\n"
                    f"document{d}:\n{hi * 150}",
                },
                {"from": "gpt", "value": ""},
            ],
        }
        for u in range(20)
        for d in range(50)
    ]
    wl2 = [
        {
            "id": str(u),
            "conversations": [
                {"from": "human", "value": f"user{u}:\n{hi * (9000 + 411 * u)}"},
                {"from": "gpt", "value": ""},
            ],
        }
        for u in range(60)
    ]
    (work / "wl1.json").write_text(json.dumps(wl1))
    (work / "wl2.json").write_text(json.dumps(wl2))


def probe_record(t0: float, rows: int, chunk: int) -> dict:
    active = chunk > 0 and rows > chunk
    split = [min(chunk, rows - o) for o in range(0, rows, chunk)] if active else [rows]
    return {
        "t0": t0,
        "t1": t0 + 1e-4,
        "mlp_calls": 32,
        "chunked_calls": 32 if active else 0,
        "unchunked_over_limit": 0,
        "chunk_sizes": [chunk],
        "mlp_rows": [rows],
        "max_gate_up_rows": max(split),
        "gate_up_rows_first": split,
        "mlp_layers": 32,
        "mlp_order_sequential": True,
    }


def synthesize(d: Path, kind: str, chunk: int, plan: str) -> None:
    """Probe records, logs and metadata as validate-e1-pdd.pbs would leave them."""
    client = json.loads((d / "client.json").read_text())
    (d / "probe").mkdir()
    start = client["sets"][0]["t_start"] - 10
    prefill = [probe_record(start, BATCH, chunk)]
    decode = [probe_record(start, BATCH, 0)]
    for s in client["sets"]:
        for r in s["requests"]:
            span = r["t_end"] - r["t_send"]
            rows = [
                min(BATCH, r["prompt_len"] - o)
                for o in range(0, r["prompt_len"], BATCH)
            ]
            for i, n in enumerate(rows):
                t = r["t_send"] + span * (i + 1) / (len(rows) + 2)
                prefill.append(probe_record(t, n, chunk))
            if kind == "pdd":
                for i in range(r["max_tokens"]):
                    t = r["t_send"] + span * (i + 1) / (r["max_tokens"] + 2)
                    decode.append(probe_record(t, 1, 0))
    write_jsonl(d / "probe" / "prefill-100.jsonl", prefill)
    if kind == "pdd":
        write_jsonl(d / "probe" / "decode-200.jsonl", decode)
        (d / "decode.log").write_text(
            "INFO GPU KV cache size: 141,152 tokens, Maximum concurrency 2.15x\n"
            "INFO Available KV cache memory: 17.23 GiB\n"
        )
    kv = "150,016" if chunk else "141,152"
    (d / "prefill.log").write_text(f"INFO GPU KV cache size: {kv} tokens, x\n")
    (d / "gpu.csv").write_text("t, 0, GPU-a, 35000\nt, 1, GPU-b, 36000\n")
    config = {
        "model": "/m",
        "dtype": "bfloat16",
        "max_model_len": 65536,
        "max_num_batched_tokens": BATCH,
        "max_num_seqs": 64,
        "gpu_memory_utilization": "0.70" if kind == "direct" else "0.90",
        "probe": True,
    }
    meta = {"kind": kind, "prefill_chunk_size": chunk, "plan": plan, "config": config}
    (d / "meta.json").write_text(json.dumps(meta))


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def build_clean_result(work: Path) -> Path:
    root = work / "result"
    root.mkdir()
    manifest = root / "prompts.json"
    for port, (name, kind, chunk, plan, shift) in enumerate(SESSIONS, start=18401):
        env = {
            "MOCK_SHIFT": str(shift),
            "MOCK_SHIFT_MIN_LEN": str(CHUNK if chunk else 0),
        }
        mock = subprocess.Popen([PY, "-I", str(MOCK), str(port)], env=env)
        try:
            time.sleep(0.8)
            base = f"http://127.0.0.1:{port}"
            if not manifest.exists():
                run_client(
                    "build", "--tokenize-url", f"{base}/tokenize",
                    "--docs-root", str(REPO / "docs"),
                    "--wl1", str(work / "wl1.json"), "--wl2", str(work / "wl2.json"),
                    "--max-model-len", "65536", "--output", str(manifest),
                )  # fmt: skip
            d = root / name
            d.mkdir()
            metrics = [f"prefill={base}/metrics"]
            if kind == "pdd":
                metrics.append(f"decode={base}/metrics")
            run_client(
                "run", "--manifest", str(manifest), "--plan", plan,
                "--session", name, "--url", f"{base}/v1/completions",
                "--metrics", *metrics, "--output", str(d / "client.json"),
            )  # fmt: skip
            synthesize(d, kind, chunk, plan)
        finally:
            mock.terminate()
            mock.wait()
    status = {name: "completed" for name, *_ in SESSIONS}
    (root / "sessions.json").write_text(json.dumps(status))
    return root


def run_client(*args: str) -> None:
    subprocess.run([PY, "-I", str(CLIENT), *args], check=True)


def analyze(path: Path) -> dict:
    proc = subprocess.run(
        [PY, "-I", str(ANALYZER), str(path)], capture_output=True, text=True
    )
    result = json.loads((path / "analysis.json").read_text())
    assert (proc.returncode == 0) == (result["status"] == "passed")
    return result


# ---------------------------------------------------------------- editing


def load(d: Path, session: str) -> dict:
    return json.loads((d / session / "client.json").read_text())


def save(d: Path, session: str, client: dict) -> None:
    (d / session / "client.json").write_text(json.dumps(client))


def requests(client: dict, set_name: str) -> list[dict]:
    return next(s for s in client["sets"] if s["name"] == set_name)["requests"]


def find_set(client: dict, set_name: str) -> dict:
    return next(s for s in client["sets"] if s["name"] == set_name)


def edit_client(session: str, fn: Callable[[dict], object]) -> Callable[[Path], None]:
    def apply(d: Path) -> None:
        client = load(d, session)
        fn(client)
        save(d, session, client)

    return apply


def edit_probe(session: str, role: str, fn) -> Callable[[Path], None]:
    def apply(d: Path) -> None:
        path = next((d / session / "probe").glob(f"{role}-*.jsonl"))
        records = [json.loads(x) for x in path.read_text().splitlines()]
        fn(records)
        write_jsonl(path, records)

    return apply


def edit_json(relpath: str, fn) -> Callable[[Path], None]:
    def apply(d: Path) -> None:
        path = d / relpath
        obj = json.loads(path.read_text())
        fn(obj)
        path.write_text(json.dumps(obj))

    return apply


def set_lp(r: dict, pos: int, value: float) -> None:
    r["top_logprobs"][pos][str(r["token_ids"][pos])] = value
    r["logprobs"][pos] = value


def make_divergence(d: Path, idx: int, gap: float, in_top: bool = True) -> None:
    """Off-a/off-b pick a; E1 picks b at position 5 of S2 request idx."""
    on = load(d, "on")
    r_on = requests(on, "S2")[idx]
    a = r_on["token_ids"][5]
    b = (a + 7) % 60000 if in_top else 59999
    for name in ("off-a", "off-b"):
        client = load(d, name)
        top = requests(client, "S2")[idx]["top_logprobs"][5]
        if in_top:
            top[str(b)] = top[str(a)] - gap
        save(d, name, client)
    r_on["token_ids"][5] = b
    r_on["logprobs"][5] = -0.05
    r_on["top_logprobs"][5][str(b)] = -0.05
    save(d, "on", on)


def divergences(gap: float, idxs=(1,), in_top: bool = True):
    def apply(d: Path) -> None:
        for i in idxs:
            make_divergence(d, i, gap, in_top)

    return apply


def shift_decode_rows(d: Path) -> None:
    window = find_set(load(d, "on"), "S2")
    path = next((d / "on" / "probe").glob("decode-*.jsonl"))
    records = [json.loads(x) for x in path.read_text().splitlines()]
    rec = next(r for r in records if window["t_start"] <= r["t0"] <= window["t_end"])
    rec.update(mlp_rows=[2], gate_up_rows_first=[2], max_gate_up_rows=2)
    write_jsonl(path, records)


def long_direct(client: dict, set_name: str) -> dict:
    return next(r for r in requests(client, set_name) if r["prompt_len"] > CHUNK)


def prompt_shift(delta: float):
    def fn(client: dict) -> None:
        for name in ("D1", "D1r"):
            r = long_direct(client, name)
            tok = str(r["prompt_token_ids"][-1])
            r["prompt_logprobs"][-1][tok][0] -= delta

    return fn


def top1_flip(client: dict) -> None:
    for name in ("D1", "D1r"):
        r = long_direct(client, name)
        pos = r["prompt_logprobs"][-1]
        pos["7"][1], pos[str(r["prompt_token_ids"][-1])][1] = 2, 1


def nan_prompt(client: dict) -> None:
    for name in ("D1", "D1r"):
        r = long_direct(client, name)
        r["prompt_logprobs"][-1][str(r["prompt_token_ids"][-1])] = [float("nan"), 2]


def bump_metric(session: str, set_name: str, label: str, name: str, by: float):
    def fn(client: dict) -> None:
        find_set(client, set_name)["metrics_after"][label][name] += by

    return fn


def both(*fns):
    def apply(d: Path) -> None:
        for fn in fns:
            fn(d)

    return apply


# ---------------------------------------------------------------- cases

BYTES = "vllm:nixl_bytes_transferred_sum"
CASES: list[tuple[str, Callable[[Path], None], set[str], str]] = [
    ("repeat_token_differs",
     edit_client("off-b", lambda c: requests(c, "S2")[2]["token_ids"].__setitem__(3, 1)),
     {"off-b:completion", "repeat:off_a_vs_off_b"}, "failed"),
    ("repeat_logprob_ulp",
     edit_client("off-b", lambda c: set_lp(requests(c, "S1")[0], 0, -0.10000001)),
     {"repeat:off_a_vs_off_b"}, "failed"),
    ("decode_activated",
     edit_probe("on", "decode", lambda rs: rs[-1].update(chunk_sizes=[4096])),
     {"on:activation"}, "failed"),
    ("prefill_unchunked_over_limit",
     edit_probe("on", "prefill", lambda rs: rs[-1].update(mlp_rows=[5000], chunked_calls=0)),
     {"on:activation"}, "failed"),
    ("gate_up_exceeds_chunk",
     edit_probe("on", "prefill", lambda rs: next(r for r in rs if r["chunked_calls"]).update(max_gate_up_rows=4100)),
     {"on:activation"}, "failed"),
    ("e1_not_exercised",
     edit_probe("on", "prefill", lambda rs: [r.update(mlp_rows=[min(r["mlp_rows"][0], CHUNK)], chunked_calls=0, gate_up_rows_first=[min(r["mlp_rows"][0], CHUNK)], max_gate_up_rows=min(r["mlp_rows"][0], CHUNK)) for r in rs[1:]]),
     {"on:e1_exercised", "matched:on_vs_off_sequential_batch_shapes"}, "failed"),
    ("nixl_failed_transfer",
     edit_client("on", bump_metric("on", "S2", "decode", "vllm:nixl_num_failed_transfers_total", 1)),
     {"on:nixl_zero_failures"}, "failed"),
    ("nixl_counter_missing",
     edit_client("ctrl", lambda c: [s["metrics_after"][lbl].pop("vllm:nixl_num_kv_expired_reqs_total") for s in c["sets"] for lbl in s["metrics_after"]]),
     {"ctrl:nixl_zero_failures"}, "failed"),
    ("request_error",
     edit_client("on", lambda c: requests(c, "S5")[3].update(error="HTTP 500: boom")),
     {"on:completion"}, "failed"),
    ("truncated_output",
     edit_client("off-b", lambda c: requests(c, "S4")[0]["token_ids"].pop()),
     {"off-b:completion", "repeat:off_a_vs_off_b"}, "failed"),
    ("prompt_echo_mismatch",
     edit_client("on", lambda c: requests(c, "S1")[0].update(prompt_token_ids=None)),
     {"on:completion", "inactive:on_vs_off_bitwise"}, "failed"),
    ("inactive_set_differs",
     edit_client("on", lambda c: set_lp(requests(c, "S1")[2], 0, -0.2)),
     {"inactive:on_vs_off_bitwise"}, "failed"),
    ("batch_shapes_unmatched", shift_decode_rows,
     {"matched:on_vs_off_sequential_batch_shapes"}, "failed"),
    ("divergence_far_from_tie", divergences(1.5),
     {"generation:divergences_are_near_ties"}, "failed"),
    ("divergence_outside_top5", divergences(0, in_top=False),
     {"generation:cross_top5_at_divergence", "generation:divergences_are_near_ties"}, "failed"),
    ("near_tie_divergence_allowed_once", divergences(0.05), set(), "passed"),
    ("too_many_divergences", divergences(0.05, idxs=(1, 2)),
     {"generation:divergence_count"}, "failed"),
    ("generation_shift_exceeds_floor",
     edit_client("on", lambda c: set_lp(requests(c, "S2")[4], 0, -0.3)),
     {"generation:max_logprob_shift"}, "failed"),
    ("prompt_logprob_max_shift", edit_client("direct-on", prompt_shift(0.5)),
     {"prompt_logprobs:max_abs_delta"}, "failed"),
    ("prompt_top1_flip_far", edit_client("direct-on", top1_flip),
     {"prompt_logprobs:top1_flips_are_near_ties"}, "failed"),
    ("direct_repeat_differs",
     edit_client("direct-off", lambda c: requests(c, "D1r")[0]["prompt_logprobs"][3]["7"].__setitem__(0, -0.3)),
     {"repeat:direct-off_D1_vs_D1r"}, "failed"),
    ("direct_inactive_differs",
     edit_client("direct-on", lambda c: requests(c, "D1")[0]["prompt_logprobs"][3]["7"].__setitem__(0, -0.3)),
     {"prompt_logprobs:inactive_bitwise_equal", "repeat:direct-on_D1_vs_D1r"}, "failed"),
    ("manifest_mismatch",
     edit_client("ctrl", lambda c: c.update(manifest_sha256="0" * 64)),
     {"complete:sessions_and_sets"}, "incomplete"),
    ("missing_session", lambda d: shutil.rmtree(d / "off-b"),
     {"complete:sessions_and_sets"}, "incomplete"),
    ("sampled_missing_from_top",
     edit_client("on", lambda c: requests(c, "S5")[0]["top_logprobs"][2].clear()),
     {"on:completion"}, "failed"),
    ("nan_logprob",
     edit_client("on", lambda c: set_lp(requests(c, "S2")[4], 0, float("nan"))),
     {"on:completion", "generation:mean_logprob_shift", "generation:max_logprob_shift"}, "failed"),
    ("inf_prompt_logprob",
     edit_client("direct-off", lambda c: requests(c, "D1c")[0]["prompt_logprobs"][2]["7"].__setitem__(0, float("-inf"))),
     {"direct-off:completion"}, "failed"),
    ("nan_prompt_logprob", edit_client("direct-on", nan_prompt),
     {"direct-on:completion", "prompt_logprobs:mean_abs_delta", "prompt_logprobs:p99_abs_delta", "prompt_logprobs:max_abs_delta"}, "failed"),
    # Completeness: any missing or unfinished session, set or request.
    ("session_still_running", edit_json("sessions.json", lambda s: s.update(ctrl="running")),
     {"complete:job_sessions"}, "incomplete"),
    ("session_skipped_walltime",
     edit_json("sessions.json", lambda s: s.update({"direct-on": "skipped_insufficient_walltime"})),
     {"complete:job_sessions"}, "incomplete"),
    ("status_file_missing", lambda d: (d / "sessions.json").unlink(),
     {"complete:job_sessions"}, "incomplete"),
    ("manifest_file_missing", lambda d: (d / "prompts.json").unlink(),
     {"complete:prompt_manifest"}, "incomplete"),
    ("set_missing", edit_client("on", lambda c: c["sets"].pop()),
     {"complete:sessions_and_sets"}, "incomplete"),
    ("request_missing", edit_client("direct-off", lambda c: requests(c, "D1c").pop()),
     {"complete:sessions_and_sets"}, "incomplete"),
    ("probe_missing", lambda d: shutil.rmtree(d / "on" / "probe"),
     {"complete:sessions_and_sets"}, "incomplete"),
    ("decode_probe_empty", lambda d: write_jsonl(next((d / "off-b" / "probe").glob("decode-*")), []),
     {"complete:sessions_and_sets"}, "incomplete"),
    ("plan_differs", edit_json("ctrl/meta.json", lambda m: m.update(plan="pdd")),
     {"complete:sessions_and_sets"}, "incomplete"),
    # Matched configuration within the PDD and direct groups.
    ("direct_utilization_differs",
     edit_json("direct-on/meta.json", lambda m: m["config"].update(gpu_memory_utilization="0.90")),
     {"matched:config_direct"}, "failed"),
    ("pdd_config_missing", edit_json("off-b/meta.json", lambda m: m.pop("config")),
     {"matched:config_pdd"}, "failed"),
    # Transfer volume: gated only with full residency evidence.
    ("bytes_differ_with_matched_evidence",
     edit_client("on", bump_metric("on", "S2", "decode", BYTES, 1000)),
     {"nixl:matched_sets_bytes_equal"}, "failed"),
    ("bytes_differ_but_decoder_hits_differ",
     edit_client("on", lambda c: [bump_metric("on", "S2", "decode", n, 16)(c) for n in (BYTES, "vllm:prefix_cache_hits_total")]),
     set(), "passed"),
    ("bytes_differ_but_preempted",
     edit_client("on", lambda c: [bump_metric("on", "S2", lbl, n, 1)(c) for lbl, n in (("decode", BYTES), ("prefill", "vllm:num_preemptions_total"))]),
     set(), "passed"),
]  # fmt: skip


def main() -> int:
    work = Path(tempfile.mkdtemp(prefix="e1-pdd-regression-"))
    write_datasets(work)
    root = build_clean_result(work)
    clean = analyze(root)
    print("clean:", clean["status"], clean["failed_gates"])
    failures = int(clean["status"] != "passed")
    data = clean.get("data", {})
    if "control_perturbation" not in data:
        failures += 1
        print("FAIL: control_perturbation not reported")
    gated = next(
        (g for g in clean["gates"] if g["name"] == "nixl:matched_sets_bytes_equal"),
        None,
    )
    if gated is None or not gated["gated"]:
        failures += 1
        print("FAIL: transfer-volume gate never applied in the clean run")
    for name, mutate, expect, status in CASES:
        case = work / f"case-{name}"
        shutil.copytree(root, case)
        mutate(case)
        result = analyze(case)
        got = set(result["failed_gates"])
        ok = result["status"] == status and got == expect
        failures += not ok
        print(f"[{'ok' if ok else 'FAIL'}] {name}: {result['status']} {sorted(got)}")
        if not ok:
            print(f"    expected: {status} {sorted(expect)}")
    print(f"{len(CASES)} cases, {failures} failures; work dir {work}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
