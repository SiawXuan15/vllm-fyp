# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression checks for the E1 compiled-prefill custom op.

Run with the B0 interpreter and the E1 checkout first on the path:
``PYTHONPATH=$E1_REPO python research/prefill_pd/tests/run_op_regression.py``.
Covers balanced chunk bounds, bitwise equivalence of the op body with the
unchunked and per-chunk MLP, a full-graph torch.compile that keeps the op as
one opaque node, the configuration guard, and the probe's op records. GPU
numerics, CUDA graphs and memory are validated by validate-e1-op.py.
"""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import types
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
FAILURES: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}{f': {detail}' if detail else ''}")
    if not ok:
        FAILURES.append(name)


def check_bounds() -> None:
    from vllm.model_executor.models.llama import hybrid_prefill_chunk_bounds

    bad = []
    for c in (1, 3, 16, 4096):
        for n in [*range(1, 70), 4095, 4096, 4097, 4527, 8192, 8193, 8209, 65536]:
            b = hybrid_prefill_chunk_bounds(n, c)
            sizes = [e - s for s, e in b]
            ok = (
                b[0][0] == 0
                and b[-1][1] == n
                and all(b[i][1] == b[i + 1][0] for i in range(len(b) - 1))
                and len(b) == -(-n // c)
                and max(sizes) <= c
                and max(sizes) - min(sizes) <= 1
                and sizes == sorted(sizes, reverse=True)
            )
            if not ok:
                bad.append((n, c, sizes))
    check("bounds:ceil_count_balanced_at_most_c", not bad, bad[:3])
    check(
        "bounds:zero_chunk_unchunked",
        hybrid_prefill_chunk_bounds(9000, 0) == [(0, 9000)],
    )
    check(
        "bounds:examples",
        [e - s for s, e in hybrid_prefill_chunk_bounds(4097, 4096)] == [2049, 2048]
        and [e - s for s, e in hybrid_prefill_chunk_bounds(8193, 4096)]
        == [2731, 2731, 2731],
    )


def build(chunk: int, impl: str, prefix: str):
    import torch

    from vllm.model_executor.models.llama import LlamaMLP

    m = LlamaMLP(
        64,
        128,
        "silu",
        prefix=prefix,
        hybrid_prefill_chunk_size=chunk,
        hybrid_prefill_impl=impl,
    ).to(torch.bfloat16)
    for param in m.parameters():
        param.data.normal_(std=0.05)
    return m


def check_module() -> None:
    import torch

    from vllm.model_executor.models.llama import hybrid_prefill_chunk_bounds

    torch.manual_seed(0)
    ref = build(0, "eager", "ref.mlp")
    op0 = build(0, "op", "op0.mlp")
    op16 = build(16, "op", "op16.mlp")
    for m in (op0, op16):
        m.load_state_dict(ref.state_dict())
    check("module:op_flag", op16.hybrid_prefill_op and not ref.hybrid_prefill_op)
    unchunked, concat = [], []
    with torch.inference_mode():
        for n in (1, 15, 16, 17, 32, 33, 50):
            x = torch.randn(n, 64, dtype=torch.bfloat16)
            unchunked.append(torch.equal(op0(x), ref(x)))
            parts = [ref(x[s:e]) for s, e in hybrid_prefill_chunk_bounds(n, 16)]
            concat.append(torch.equal(op16(x), torch.cat(parts)))
    check("module:op_unchunked_bitwise_equals_reference", all(unchunked))
    from vllm.model_executor.models.llama import _llama_hybrid_prefill_mlp_fake

    x = torch.randn(64, 50, dtype=torch.bfloat16).t()  # non-contiguous rows
    before = x.clone()
    with torch.inference_mode():
        y = op16(x)
    fake = _llama_hybrid_prefill_mlp_fake(x, "op16.mlp")
    check(
        "module:input_unchanged_output_new_contiguous",
        torch.equal(x, before)
        and y.is_contiguous()
        and y.untyped_storage().data_ptr() != x.untyped_storage().data_ptr(),
    )
    check(
        "module:fake_matches_real_layout",
        fake.shape == y.shape and fake.dtype == y.dtype and fake.is_contiguous(),
    )
    check("module:op_balanced_bitwise_equals_chunk_concat", all(concat))


def check_compiled() -> None:
    import torch

    torch.manual_seed(1)
    op16 = build(16, "op", "compiled.mlp")
    ref = build(0, "eager", "compiled_ref.mlp")
    graphs: dict[str, list] = {"op": [], "ref": []}

    def backend(key):
        def compile_fn(gm, inputs):
            graphs[key].append([str(n.target) for n in gm.graph.nodes])
            return gm.forward

        return compile_fn

    torch._dynamo.reset()
    f_op = torch.compile(op16, backend=backend("op"), dynamic=True, fullgraph=True)
    f_ref = torch.compile(ref, backend=backend("ref"), dynamic=True, fullgraph=True)
    same = []
    with torch.inference_mode():
        for n in (17, 33, 50, 64):
            x = torch.randn(n, 64, dtype=torch.bfloat16)
            same.append(torch.equal(f_op(x), op16(x)))
            f_ref(x)
    op_targets = [t for g in graphs["op"] for t in g]
    check("compiled:fullgraph_one_graph_for_dynamic_rows", len(graphs["op"]) == 1)
    check(
        "compiled:op_is_one_opaque_node",
        sum(t.startswith("vllm.llama_hybrid_prefill_mlp") for t in op_targets) == 1
        and not any("linear" in t or "mm" in t for t in op_targets),
        op_targets,
    )
    check(
        "compiled:reference_has_no_op",
        not any("hybrid_prefill" in t for g in graphs["ref"] for t in g),
    )
    check("compiled:outputs_equal_eager_op", all(same))
    torch._dynamo.reset()
    f_aot = torch.compile(op16, backend="aot_eager", dynamic=True, fullgraph=True)
    with torch.inference_mode():
        aot = []
        for n in (17, 40):
            x = torch.randn(n, 64, dtype=torch.bfloat16)
            aot.append(torch.equal(f_aot(x), op16(x)))
    check("compiled:aot_eager_functionalized_equal", all(aot))


class FakeConfig:
    def __init__(self, **kw):
        from vllm.config.vllm import VllmConfig

        self._get_mode = types.MethodType(VllmConfig.get_hybrid_prefill_mode, self)
        self.get_hybrid_prefill_chunk_size = types.MethodType(
            VllmConfig.get_hybrid_prefill_chunk_size, self
        )
        import torch

        from vllm.config.compilation import CompilationMode, CUDAGraphMode

        hf = types.SimpleNamespace(
            model_type="llama",
            mlp_bias=kw.pop("mlp_bias", False),
            hidden_act=kw.pop("hidden_act", "silu"),
        )
        eager = kw.pop("enforce_eager", False)
        self.model_config = types.SimpleNamespace(
            hf_config=hf,
            architectures=["LlamaForCausalLM"],
            model_impl="auto",
            model_class_overrides=None,
            runner_type="generate",
            dtype=kw.pop("dtype", torch.bfloat16),
            quantization=kw.pop("quantization", None),
            enforce_eager=eager,
        )
        self.quant_config = None
        self.compilation_config = types.SimpleNamespace(
            mode=CompilationMode.NONE if eager else CompilationMode.VLLM_COMPILE,
            cudagraph_mode=CUDAGraphMode.NONE if eager else CUDAGraphMode.PIECEWISE,
        )
        self.parallel_config = types.SimpleNamespace(
            tensor_parallel_size=kw.pop("tp", 1),
            pipeline_parallel_size=1,
            data_parallel_size=kw.pop("dp", 1),
            prefill_context_parallel_size=kw.pop("pcp", 1),
            decode_context_parallel_size=1,
        )
        self.offload_config = types.SimpleNamespace(
            uva=types.SimpleNamespace(cpu_offload_gb=kw.pop("offload_gb", 0)),
            prefetch=types.SimpleNamespace(offload_group_size=0),
        )
        self.lora_config = None
        self.speculative_config = None
        role = kw.pop("role", "producer")
        self.kv_transfer_config = types.SimpleNamespace(
            is_kv_producer=role == "producer", is_kv_consumer=role == "consumer"
        )
        assert not kw, kw

    def mode(self):
        return self._get_mode()


def guard(env: dict, **kw):
    saved = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        return FakeConfig(**kw).mode()
    except ValueError as e:
        return f"ValueError: {e}"
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def check_guard() -> None:
    op = {"VLLM_HYBRID_PREFILL_IMPL": "op"}
    c = "VLLM_HYBRID_PREFILL_CHUNK_SIZE"
    cases = {
        "default_off": (guard({c: "0"}), ("none", 0)),
        "eager_valid": (guard({c: "4096"}, enforce_eager=True), ("eager", 4096)),
        "op_balanced": (guard({**op, c: "4096"}), ("op", 4096)),
        "op_unchunked": (guard({**op, c: "0"}), ("op", 0)),
        "op_eager_allowed": (guard({**op, c: "16"}, enforce_eager=True), ("op", 16)),
        "op_consumer_off": (guard({**op, c: "4096"}, role="consumer"), ("none", 0)),
        "eager_consumer_off": (guard({c: "4096"}, role="consumer"), ("none", 0)),
    }
    for name, (got, want) in cases.items():
        check(f"guard:{name}", got == want, got)
    eager_msg = guard({c: "4096"})
    check(
        "guard:eager_requires_enforce_eager_unchanged_message",
        isinstance(eager_msg, str) and "--enforce-eager" in eager_msg,
        eager_msg,
    )
    rejected = {
        "op_chunk_above_4096": guard({**op, c: "4097"}),
        "op_negative_chunk": guard({**op, c: "-1"}),
        "op_mlp_bias": guard({**op, c: "4096"}, mlp_bias=True),
        "op_gelu": guard({**op, c: "4096"}, hidden_act="gelu"),
        "op_tp2": guard({**op, c: "4096"}, tp=2),
        "op_dp2": guard({**op, c: "4096"}, dp=2),
        "op_pcp2": guard({**op, c: "4096"}, pcp=2),
        "op_offload": guard({**op, c: "4096"}, offload_gb=1),
        "op_quantized": guard({**op, c: "4096"}, quantization="fp8"),
        "op_fp16": guard({**op, c: "4096"}, dtype=__import__("torch").float16),
        "op_unchunked_mlp_bias": guard({**op, c: "0"}, mlp_bias=True),
        "unknown_impl": guard({"VLLM_HYBRID_PREFILL_IMPL": "graph", c: "4096"}),
    }
    for name, got in rejected.items():
        check(f"guard:rejects_{name}", isinstance(got, str), got)


PROBE_CHILD = textwrap.dedent(
    """
    import sys, tempfile, torch
    sys.path.insert(0, sys.argv[1])
    import e1_worker_probe as probe
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment
    from vllm.distributed import initialize_model_parallel
    from vllm.model_executor.models.llama import LlamaMLP
    from vllm.config.compilation import CompilationConfig, CompilationMode
    cfg = VllmConfig(device_config=DeviceConfig(device="cpu"),
                     compilation_config=CompilationConfig(
                         mode=CompilationMode.NONE, custom_ops=["none"]))
    tmp = tempfile.mkdtemp()
    with set_current_vllm_config(cfg):
        init_distributed_environment(1, 0, f"file://{tmp}/s", 0, "gloo")
        initialize_model_parallel(1, 1)
        torch.manual_seed(0)
        layers = [LlamaMLP(64, 128, "silu", prefix=f"p{i}.mlp",
                           hybrid_prefill_chunk_size=16, hybrid_prefill_impl="op")
                  for i in range(3)]
    for m in layers:
        for param in m.parameters():
            param.data.normal_(std=0.05)
    with torch.inference_mode():
        for n in (40, 8):
            x = torch.randn(n, 64)
            for m in layers:
                x = m(x)
    probe._op_recorder.flush()
    """
)


def check_probe() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "E1_PROBE_DIR": tmp,
            "E1_PROBE_OP": "1",
            "E1_PROBE_LABEL": "prefill",
        }
        proc = subprocess.run(
            [sys.executable, "-c", PROBE_CHILD, str(SCRIPTS)],
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode:
            check("probe:child_ran", False, proc.stderr[-800:])
            return
        records = [
            json.loads(line)
            for p in Path(tmp).glob("*.jsonl")
            for line in p.read_text().splitlines()
        ]
    want = [
        {"rows": [40], "layers": 3, "chunkings": [[14, 13, 13]], "max": 14},
        {"rows": [8], "layers": 3, "chunkings": [[8]], "max": 8},
    ]
    got = [
        {
            "rows": r["rows"],
            "layers": r["layers"],
            "chunkings": r["chunkings"],
            "max": r["max_chunk_rows"],
        }
        for r in records
    ]
    check("probe:op_forward_records", got == want, got)
    check(
        "probe:sequential_no_outside_calls",
        all(
            r["kind"] == "op_forward"
            and r["order_sequential"]
            and r["calls"] == 3
            and r["calls_outside_op"] == 0
            and r["chunk_sizes"] == [16]
            for r in records
        ),
    )


ONE_PROCESS = textwrap.dedent("""
    # The validator's old behaviour: every shape in one process.
    import importlib.util, json, sys, tempfile
    from pathlib import Path
    path = Path(sys.argv[1])
    spec = importlib.util.spec_from_file_location("v", path)
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment
    from vllm.distributed import initialize_model_parallel
    def broken(*a, **k):
        raise RuntimeError("injected multilayer fault")
    v.multilayer_phase = broken
    kw = {"device_config": DeviceConfig(device="cpu")}
    report = {"shapes": {}, "failures": [], "_device_kw": kw}
    with set_current_vllm_config(VllmConfig(**kw)), \\
            tempfile.TemporaryDirectory() as t:
        init_distributed_environment(1, 0, f"file://{t}/s", 0, "gloo")
        initialize_model_parallel(1, 1)
        for shape in v.SMOKE_SHAPES:
            v.run_shape(report, shape, "cpu", "aot_eager", True, lambda: None)
    print(json.dumps(v.summarize(report), default=str))
""")


def check_validator_isolation() -> None:
    """Reproduces NSCC job 26633348 (recompile limit hit on the second shape)."""
    import importlib.util

    validator = SCRIPTS / "validate-e1-op.py"
    env = dict(os.environ)
    out = subprocess.run(
        [sys.executable, "-c", ONE_PROCESS, str(validator)],
        capture_output=True,
        text=True,
        env=env,
    )
    try:
        d = json.loads(out.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        check("isolation:one_process_repro_ran", False, out.stderr[-500:])
        return
    first, second = (
        d["shapes"]["/".join(map(str, s))] for s in ((64, 128, 16), (32, 96, 8))
    )
    errors = [
        c["gates"].get("case_completed", {}).get("error", "")
        for c in second["cases"].values()
    ]
    check(
        "isolation:one_process_hits_recompile_limit_on_second_shape",
        second["graph_counts"] == {"ref": 1, "op0": 1}
        and first["graph_counts"] == {"ref": 2, "op0": 2, "opc": 2}
        and errors
        and all("FailOnRecompileLimitHit" in e for e in errors),
        (first["graph_counts"], second["graph_counts"], errors[:1]),
    )
    cats = d["failures_by_category"]
    check(
        "execution:case_exceptions_are_execution_failures",
        all(c["status"] == "execution_error" for c in second["cases"].values())
        and all(
            c["phases"]["compiled"] == "execution_error"
            for c in second["cases"].values()
        )
        and cats["execution"]
        and not cats["numerical"],
        {k: len(v) for k, v in cats.items()},
    )
    check(
        "execution:untested_phases_not_passes",
        set(second["phases"].values()) == {"untested"}
        and "recompile" not in second
        and "multilayer" not in second
        and d["coverage"]["32/96/8"]["cases_completed"] == 0,
        second["phases"],
    )
    check(
        "execution:shape_phase_exception_is_execution_failure",
        first["phases"]["multilayer"] == "execution_error"
        and first["phases"]["recompile"] == "completed"
        and any(f.endswith("multilayer/phase_completed") for f in cats["execution"]),
        first["phases"],
    )

    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        run = subprocess.run(
            [sys.executable, str(validator), "--smoke", "--output", str(result)],
            capture_output=True,
            text=True,
            env=env,
        )
        d = json.loads(result.read_text()) if result.exists() else {}
    procs = d.get("processes", {})
    check(
        "isolation:fresh_process_per_shape_passes",
        run.returncode == 0
        and len(procs) == 2
        and len({p["pid"] for p in procs.values()}) == 2
        and all(p["recompile_limit"] == 8 for p in procs.values())
        and all(
            sh["graph_counts"] == {"ref": 2, "op0": 2, "opc": 2}
            and set(sh["phases"].values()) == {"completed"}
            for sh in d["shapes"].values()
        )
        and not d["all_failures"],
        (run.returncode, d.get("all_failures", [])[:3], run.stderr[-300:]),
    )
    check(
        "multilayer:32_layers_compile_once_no_recompile",
        all(
            sh["multilayer"]["gates"]["multilayer:graphs_not_per_layer"][
                "warm_up_graphs"
            ]
            <= 2
            and not sh["multilayer"]["failures"]
            for sh in d.get("shapes", {}).values()
        ),
    )

    spec = importlib.util.spec_from_file_location("validator", validator)
    v = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v)
    real_run = v.subprocess.run
    v.subprocess.run = lambda *a, **k: types.SimpleNamespace(returncode=-11)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            data = v.summarize(v.run_parent(Path(tmp) / "r.json", smoke=True))
    finally:
        v.subprocess.run = real_run
    check(
        "execution:crashed_shape_process_is_execution_failure",
        len(data["failures_by_category"]["execution"]) == 2
        and data["shapes"] == {}
        and len(data["shapes_not_run"]) == 2
        and all(
            str(c["shape_phases"]).startswith("untested")
            for c in data["coverage"].values()
        ),
        data["failures_by_category"]["execution"],
    )


def main() -> None:
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )

    check_bounds()
    check_guard()
    from vllm.config.compilation import CompilationConfig, CompilationMode

    # Mode NONE keeps SiluAndMul's native fallback uncompiled (no CPU C++
    # toolchain here); check_compiled uses its own recording backend.
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, custom_ops=["none"]
        ),
    )
    with set_current_vllm_config(config), tempfile.TemporaryDirectory() as tmp:
        init_distributed_environment(1, 0, f"file://{tmp}/s", 0, "gloo")
        initialize_model_parallel(1, 1)
        check_module()
        check_compiled()
    check_probe()
    check_validator_isolation()
    print(f"{'FAILED' if FAILURES else 'PASSED'}: {len(FAILURES)} failure(s)")
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
