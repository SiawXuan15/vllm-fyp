# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone validation of the E1 compiled-prefill custom op on one A100.

``VLLM_HYBRID_PREFILL_IMPL=op`` runs every ``LlamaMLP`` as the opaque custom op
``vllm::llama_hybrid_prefill_mlp`` with balanced chunks (ceil(n / C) chunks of
at most C rows). Three modules share one set of weights: the reference (no op,
as compiled B0 and E1-off), ``op0`` (the op without chunking, E1-op) and
``opc`` (balanced chunks, E1-on). Phases per shape:

* eager: the op body equals the reference bitwise without chunking and equals
  the concatenated per-chunk reference bitwise with chunking; observed chunk
  sizes; accuracy against float64 with the frozen thresholds of
  validate-e1-mlp.py, per chunk.
* compiled: Inductor with dynamic rows and fullgraph=True, built under a
  compiled vLLM configuration (custom ops disabled, as in compiled B0); the op
  stays one opaque node, its compiled output equals calling its body directly,
  and op0 / opc stay within the thresholds of the compiled reference.
* CUDA graphs: capture and replay of the compiled op at sizes up to the
  default capture limit of the frozen configuration (128); replay never runs
  the op body and matches a direct call bitwise.
* memory: measured incremental peaks, gated exactly against the caching
  allocator model in e1_alloc_model.py (default allocator settings, checked);
  the theoretical formula of validate-e1-mlp.py is reported alongside.
* multilayer: 32 op MLPs with distinct layer names compiled once, as one
  model; the layers must not need their own graphs or recompile later.

Each shape runs in its own fresh process, because every LlamaMLP instance
shares one Dynamo cache keyed on ``LlamaMLP.forward`` and guarded on instance
attributes such as the layer name: in one process the second shape exhausted
the default recompile limit of 8 (NSCC job 26633348). The default limit and
fullgraph=True are kept. A phase that raises is an execution failure, and
phases after it are reported as untested, never as passed.

Thresholds come from validate-e1-mlp.py and are not changed here. Exits 1 on
any gating failure. ``--smoke`` runs two small shapes on CPU with the
aot_eager backend (no CUDA graphs or memory), to test this script itself.
"""

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import traceback
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("e1_mlp", HERE / "validate-e1-mlp.py")
MLP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MLP)

_alloc_spec = importlib.util.spec_from_file_location(
    "e1_alloc_model", HERE / "e1_alloc_model.py"
)
alloc = importlib.util.module_from_spec(_alloc_spec)
_alloc_spec.loader.exec_module(alloc)

SHAPES = MLP.SHAPES
CAPTURE_LIMIT = 128
CUDAGRAPH_SIZES = (1, 8, CAPTURE_LIMIT)
# Two small CPU shapes, so --smoke also exercises per-shape process isolation.
SMOKE_SHAPES = (SHAPES[0], (32, 96, 8))
MULTILAYER_LAYERS = 32  # Llama-3.1-8B decoder layers
DEFAULT_RECOMPILE_LIMIT = 8
CASE_PHASES = ("eager", "compiled", "memory")
SHAPE_PHASES = ("structure", "recompile", "multilayer", "cudagraph")
EXECUTION_GATES = (
    "case_completed",
    "phase_completed",
    "all_cases_completed",
    "shape_process_completed",
)


def token_counts(c: int) -> list[int]:
    counts = (1, min(CAPTURE_LIMIT, c), c - 1, c, c + 1, c + c // 8, 2 * c)
    return sorted(set(counts + (2 * c + 1, 2 * c + 17)))


def gate(record, name, passed, **detail):
    MLP.gate(record, name, passed, **detail)


def build(hidden, intermediate, chunk, device, compiled_config, tag):
    """Reference, op0 and opc with identical weights, under the given config."""
    import torch

    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.llama import LlamaMLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    torch.manual_seed(0)
    with (
        set_current_vllm_config(compiled_config),
        set_default_torch_dtype(torch.bfloat16),
        torch.device(device),
    ):
        ref = LlamaMLP(hidden, intermediate, "silu", prefix=f"{tag}.ref")
        op0 = LlamaMLP(
            hidden,
            intermediate,
            "silu",
            prefix=f"{tag}.op0",
            hybrid_prefill_chunk_size=0,
            hybrid_prefill_impl="op",
        )
        opc = LlamaMLP(
            hidden,
            intermediate,
            "silu",
            prefix=f"{tag}.opc",
            hybrid_prefill_chunk_size=chunk,
            hybrid_prefill_impl="op",
        )
        ref.gate_up_proj.weight.normal_(std=1 / math.sqrt(hidden))
        ref.down_proj.weight.normal_(std=1 / math.sqrt(intermediate))
        op0.load_state_dict(ref.state_dict())
        opc.load_state_dict(ref.state_dict())
    assert op0.hybrid_prefill_op and opc.hybrid_prefill_op and not ref.hybrid_prefill_op
    return ref, op0, opc


def observed_chunks(module, x):
    """Rows of every gate_up_proj call during one eager op-body call."""
    rows = []
    handle = module.gate_up_proj.register_forward_pre_hook(
        lambda _m, args: rows.append(int(args[0].shape[0]))
    )
    try:
        out = module.hybrid_prefill_forward(x)
    finally:
        handle.remove()
    return out, rows


def accuracy(record, prefix, actual, reference, f64, bounds, floor):
    """Per-chunk NRMSE vs the reference and error ratio vs float64 (gating)."""
    worst = {"nrmse": 0.0, "ratio": 0.0}
    for i, (s, e) in enumerate(bounds):
        ref_err = MLP.rms(reference[s:e].double() - f64[s:e])
        err = MLP.rms(actual[s:e].double() - f64[s:e])
        nrmse = MLP.rms(actual[s:e].double() - reference[s:e].double()) / max(
            MLP.rms(reference[s:e]), floor
        )
        ratio = err / max(ref_err, floor)
        worst["nrmse"] = max(worst["nrmse"], nrmse)
        worst["ratio"] = max(worst["ratio"], ratio)
        record.setdefault("chunks", {})[f"{prefix}_{i}"] = dict(
            rows=[s, e], nrmse=nrmse, error=err, reference_error=ref_err, ratio=ratio
        )
    gate(
        record,
        f"{prefix}_nrmse",
        worst["nrmse"] <= MLP.CHUNK_NRMSE_LIMIT,
        worst=worst["nrmse"],
        limit=MLP.CHUNK_NRMSE_LIMIT,
    )
    gate(
        record,
        f"{prefix}_error_ratio",
        worst["ratio"] <= MLP.ERROR_RATIO_LIMIT,
        worst=worst["ratio"],
        limit=MLP.ERROR_RATIO_LIMIT,
    )


def float64_of(module, x):
    w = module.gate_up_proj.weight.double()
    return MLP.float64_mlp(x, w, module.down_proj.weight.double())


def eager_phase(record, mods, x, chunk):
    import torch

    from vllm.model_executor.models.llama import hybrid_prefill_chunk_bounds

    ref, op0, opc = mods
    n = x.shape[0]
    x_before = x.clone()
    bounds = hybrid_prefill_chunk_bounds(n, chunk)
    y_ref = ref(x)
    gate(record, "eager:op0_bitwise_reference", MLP.bitwise_equal(op0(x), y_ref))
    y_opc, rows = observed_chunks(opc, x)
    concat = torch.cat([ref(x[s:e]) for s, e in bounds])
    gate(record, "eager:opc_bitwise_chunk_concat", MLP.bitwise_equal(y_opc, concat))
    gate(record, "eager:opc_forward_is_op_body", MLP.bitwise_equal(opc(x), y_opc))
    gate(record, "eager:input_unchanged", MLP.bitwise_equal(x, x_before))
    sizes = [e - s for s, e in bounds]
    gate(
        record,
        "eager:observed_balanced_chunks",
        rows == sizes
        and len(rows) == -(-n // chunk)
        and max(rows) <= chunk
        and max(rows) - min(rows) <= 1,
        observed=rows,
    )
    if len(bounds) > 1:
        f64 = float64_of(ref, x)
        floor = MLP.ERROR_FLOOR_FRACTION * MLP.rms(f64)
        accuracy(record, "eager:chunk", y_opc, y_ref, f64, bounds, floor)
    return bounds


def compile_module(module, backend, graphs, key):
    import torch

    def recording(gm, inputs):
        graphs.setdefault(key, []).append([str(n.target) for n in gm.graph.nodes])
        if backend == "inductor":
            from torch._inductor.compile_fx import compile_fx

            return compile_fx(gm, inputs)
        from torch._dynamo.backends.common import aot_autograd

        return aot_autograd(fw_compiler=lambda g, _i: g.forward)(gm, inputs)

    return torch.compile(module, backend=recording, dynamic=True, fullgraph=True)


def compiled_phase(record, mods, compiled, x, chunk):
    from vllm.model_executor.models.llama import hybrid_prefill_chunk_bounds

    ref, op0, opc = mods
    c_ref, c_op0, c_opc = compiled
    n = x.shape[0]
    x_before = x.clone()
    y_ref, y_op0, y_opc = c_ref(x), c_op0(x), c_opc(x)
    gate(record, "compiled:input_unchanged", MLP.bitwise_equal(x, x_before))
    gate(
        record,
        "compiled:outputs_new_contiguous",
        all(
            y.is_contiguous()
            and y.shape == x.shape
            and y.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
            for y in (y_op0, y_opc)
        ),
    )
    gate(
        record,
        "compiled:opc_bitwise_op_body",
        MLP.bitwise_equal(y_opc, opc.hybrid_prefill_forward(x)),
    )
    gate(
        record,
        "compiled:op0_bitwise_op_body",
        MLP.bitwise_equal(y_op0, op0.hybrid_prefill_forward(x)),
    )
    record["compiled_op0_bitwise_compiled_reference"] = MLP.bitwise_equal(y_op0, y_ref)
    record["compiled_opc_bitwise_compiled_reference"] = MLP.bitwise_equal(y_opc, y_ref)
    f64 = float64_of(ref, x)
    floor = MLP.ERROR_FLOOR_FRACTION * MLP.rms(f64)
    accuracy(record, "compiled:op0_vs_ref", y_op0, y_ref, f64, [(0, n)], floor)
    bounds = hybrid_prefill_chunk_bounds(n, chunk)
    accuracy(record, "compiled:opc_vs_ref_chunk", y_opc, y_ref, f64, bounds, floor)


def recompile_phase(report, compiled, hidden, chunk, smoke):
    """After warm-up, new row counts must not compile again.

    Counts Dynamo graphs, which include the outer compiled modules and the
    separately compiled SiluAndMul that runs inside the op body.
    """
    import torch
    from torch._dynamo.utils import counters

    rec = {"gates": {}, "failures": []}
    sizes = sorted({3, chunk + 3, chunk + chunk // 3, 2 * chunk - 1, 2 * chunk + 5})
    before = counters["stats"]["unique_graphs"]
    with torch.inference_mode():
        for n in sizes:
            x = (
                torch.randn(n, hidden, dtype=torch.bfloat16)
                if smoke
                else (MLP.make_input(n, hidden))
            )
            for f in compiled:
                f(x)
    new = counters["stats"]["unique_graphs"] - before
    gate(
        rec,
        "compiled:no_recompile_for_new_row_counts",
        new == 0,
        new_graphs=new,
        sizes=sizes,
    )
    report["recompile"] = rec


def multilayer_phase(report, hidden, intermediate, chunk, device, backend, cfg, smoke):
    """32 op MLPs with distinct layer names, compiled once as a model would be.

    Every layer's name is a constant inside one traced frame, so the layers
    must not need their own graphs, and new row counts after warm-up must not
    compile again (including SiluAndMul inside the op bodies).
    """
    import torch
    from torch._dynamo.utils import counters

    from vllm.config import set_current_vllm_config
    from vllm.model_executor.models.llama import LlamaMLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    rec = {"gates": {}, "failures": []}
    report["multilayer"] = rec
    torch.manual_seed(1)
    with (
        set_current_vllm_config(cfg),
        set_default_torch_dtype(torch.bfloat16),
        torch.device(device),
    ):
        layers = torch.nn.ModuleList(
            LlamaMLP(
                hidden,
                intermediate,
                "silu",
                prefix=f"ml{hidden}.layers.{i}.mlp",
                hybrid_prefill_chunk_size=chunk,
                hybrid_prefill_impl="op",
            )
            for i in range(MULTILAYER_LAYERS)
        )
        for layer in layers:
            layer.gate_up_proj.weight.normal_(std=1 / math.sqrt(hidden))
            layer.down_proj.weight.normal_(std=1 / math.sqrt(intermediate))

    class Stack(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = layers

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    stack = Stack()
    graphs: dict[str, list] = {}
    compiled = compile_module(stack, backend, graphs, "stack")

    def make(n):
        if smoke:
            return torch.randn(n, hidden, dtype=torch.bfloat16)
        return MLP.make_input(n, hidden)

    def bodies(x):
        for layer in layers:
            x = layer.hybrid_prefill_forward(x)
        return x

    warm = (1, 2)
    later = sorted({3, chunk + 1, 2 * chunk + 5})
    start = counters["stats"]["unique_graphs"]
    with torch.inference_mode():
        for n in warm:
            compiled(make(n))
        warm_graphs = counters["stats"]["unique_graphs"] - start
        before = counters["stats"]["unique_graphs"]
        same = []
        for n in later:
            x = make(n)
            same.append(MLP.bitwise_equal(compiled(x), bodies(x)))
        new = counters["stats"]["unique_graphs"] - before
    ops = [
        sum(t.startswith("vllm.llama_hybrid_prefill_mlp") for t in g)
        for g in graphs.get("stack", [])
    ]
    gate(
        rec,
        "multilayer:graphs_not_per_layer",
        0 < warm_graphs < MULTILAYER_LAYERS,
        warm_up_graphs=warm_graphs,
        layers=MULTILAYER_LAYERS,
    )
    gate(
        rec,
        "multilayer:one_op_node_per_layer",
        bool(ops) and all(k == MULTILAYER_LAYERS for k in ops),
        op_nodes=ops,
    )
    gate(
        rec,
        "multilayer:no_recompile_after_warm_up",
        new == 0,
        new_graphs=new,
        sizes=later,
    )
    gate(rec, "multilayer:bitwise_equal_op_bodies", all(same))


def cudagraph_phase(report, compiled_opc, opc, hidden):
    """Capture the compiled op at each size; replay must not run the op body."""
    import torch

    calls = {"n": 0}
    body = type(opc).hybrid_prefill_forward

    def counting(self, x):
        calls["n"] += 1
        return body(self, x)

    results = {}
    type(opc).hybrid_prefill_forward = counting
    try:
        for n in CUDAGRAPH_SIZES:
            rec = {"gates": {}, "failures": []}
            try:
                static = MLP.make_input(n, hidden)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        compiled_opc(static)
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out = compiled_opc(static)
                fresh = MLP.make_input(n + 1000, hidden)[:n]
                static.copy_(fresh)
                before = calls["n"]
                graph.replay()
                torch.accelerator.synchronize()
                replay_calls = calls["n"] - before
                expected = body(opc, fresh)
                gate(
                    rec,
                    "cudagraph:replay_skips_op_body",
                    replay_calls == 0,
                    calls=replay_calls,
                )
                gate(
                    rec,
                    "cudagraph:replay_bitwise_direct",
                    MLP.bitwise_equal(out, expected),
                )
            except Exception as e:  # recorded, never fatal for other sizes
                gate(
                    rec,
                    "cudagraph:captured",
                    False,
                    error=f"{type(e).__name__}: {e}",
                    trace=traceback.format_exc(),
                )
            results[str(n)] = rec
    finally:
        type(opc).hybrid_prefill_forward = body
    report["cudagraphs"] = results


ALLOC_CONF_ENV_VARS = (
    "PYTORCH_ALLOC_CONF",
    "PYTORCH_CUDA_ALLOC_CONF",
    "PYTORCH_HIP_ALLOC_CONF",
)


def allocator_config() -> dict:
    """The allocator settings the exact memory model assumes (default)."""
    import torch

    env = {k: os.environ.get(k) for k in ALLOC_CONF_ENV_VARS}
    backend = torch.cuda.get_allocator_backend()
    return dict(
        env=env,
        backend=backend,
        default=backend == "native" and not any(env.values()),
    )


def free_cached_blocks() -> list[tuple[int, bool]]:
    """Inactive cached blocks the call could reuse, as (size, small pool)."""
    import torch

    return [
        (b["size"], seg["segment_type"] == "small")
        for seg in torch.cuda.memory_snapshot()
        for b in seg["blocks"]
        if b["state"] == "inactive"
    ]


def peak_bytes(fn, x) -> dict:
    import torch

    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    torch.accelerator.reset_peak_memory_stats()
    base = torch.accelerator.memory_allocated()
    free = free_cached_blocks()
    y = fn(x)
    torch.accelerator.synchronize()
    peak = torch.accelerator.max_memory_allocated() - base
    del y
    return dict(peak=peak, free_cached_blocks=free)


def memory_phase(record, eager_mods, compiled, x, hidden, intermediate, chunk):
    """Measured peaks; exact gates against the allocator model.

    ``predicted_balanced`` / ``predicted_fixed_chunk`` keep the theoretical
    tensor-bytes formula of validate-e1-mlp.py (512-byte rounding only),
    reported, not gated: it omits the allocator's unsplit-block slack (NSCC
    job 26642143). Compiled peaks depend on Inductor's buffer planning and
    are not modelled.
    """
    from vllm.model_executor.models.llama import hybrid_prefill_chunk_bounds

    n = x.shape[0]
    bounds = hybrid_prefill_chunk_bounds(n, chunk)
    largest = max(e - s for s, e in bounds)
    balanced = MLP.predicted_peaks(n, hidden, intermediate, largest)
    fixed = MLP.predicted_peaks(n, hidden, intermediate, chunk)
    ref, _, opc = eager_mods
    runs = {
        "eager_reference": peak_bytes(ref, x),
        "eager_opc": peak_bytes(opc, x),
        "compiled_reference": peak_bytes(compiled[0], x),
        "compiled_op0": peak_bytes(compiled[1], x),
        "compiled_opc": peak_bytes(compiled[2], x),
    }
    measured = {k: v["peak"] for k, v in runs.items()}
    config = allocator_config()

    def model(path_bounds, free):
        return alloc.predict_peak(
            n, hidden, intermediate, path_bounds, free_blocks=free
        )

    whole = [(0, n)]
    model_pred = {
        "eager_reference": model(whole, runs["eager_reference"]["free_cached_blocks"]),
        "eager_opc": model(bounds, runs["eager_opc"]["free_cached_blocks"]),
        "eager_fixed_chunk": model(
            alloc.fixed_bounds(n, chunk), runs["eager_opc"]["free_cached_blocks"]
        ),
    }
    theoretical = balanced["allocator_rounded"]
    record["memory"] = dict(
        measured=measured,
        free_cached_blocks={k: v["free_cached_blocks"] for k, v in runs.items()},
        allocator_config=config,
        predicted_balanced=balanced,
        predicted_fixed_chunk=fixed,
        predicted_allocator_model={k: v["peak"] for k, v in model_pred.items()},
        allocator_model_detail=model_pred,
        theoretical_slack=dict(
            eager_reference=measured["eager_reference"] - theoretical["reference"],
            eager_opc=measured["eager_opc"] - theoretical["chunked"],
        ),
        largest_chunk=largest,
        measured_savings=dict(
            eager_opc_vs_reference=1
            - measured["eager_opc"] / measured["eager_reference"],
            compiled_opc_vs_reference=1
            - measured["compiled_opc"] / measured["compiled_reference"],
            compiled_opc_vs_op0=1 - measured["compiled_opc"] / measured["compiled_op0"],
        ),
        theoretical_savings=dict(
            balanced_vs_reference=1 - theoretical["chunked"] / theoretical["reference"]
        ),
    )
    gate(record, "memory:allocator_config_default", config["default"], **config)
    for key in ("eager_reference", "eager_opc"):
        gate(
            record,
            f"memory:{key}_matches_allocator_model",
            measured[key] == model_pred[key]["peak"],
            measured=measured[key],
            predicted=model_pred[key]["peak"],
        )
    slack = measured["eager_opc"] - theoretical["chunked"]
    gate(
        record,
        "memory:eager_opc_slack_within_split_bound",
        0 <= slack <= model_pred["eager_opc"]["split_slack_bound"],
        slack=slack,
        bound=model_pred["eager_opc"]["split_slack_bound"],
    )
    gate(
        record,
        "memory:eager_opc_not_above_fixed_chunk_allocator_model",
        measured["eager_opc"] <= model_pred["eager_fixed_chunk"]["peak"],
        measured=measured["eager_opc"],
        fixed=model_pred["eager_fixed_chunk"]["peak"],
    )
    if n > chunk:
        gate(
            record,
            "memory:compiled_opc_below_compiled_op0",
            measured["compiled_opc"] < measured["compiled_op0"],
            opc=measured["compiled_opc"],
            op0=measured["compiled_op0"],
        )


def execution_error(record, name, e):
    gate(
        record,
        name,
        False,
        error=f"{type(e).__name__}: {e}",
        trace=traceback.format_exc(),
    )


def eager_step(rec, mods, x, chunk):
    rec["bounds"] = eager_phase(rec, mods, x, chunk)


def run_case(rec, steps):
    """Run a case's phases in order; an exception leaves later phases untested."""
    phases = rec["phases"] = {name: "untested" for name, _ in steps}
    for name, fn in steps:
        try:
            fn()
        except Exception as e:
            phases[name] = "execution_error"
            execution_error(rec, "case_completed", e)
            break
        phases[name] = "completed"
    rec["status"] = (
        "execution_error" if "execution_error" in phases.values() else "completed"
    )


def run_shape(report, shape, device, backend, smoke, save):
    import torch

    from vllm.config import VllmConfig
    from vllm.config.compilation import CompilationConfig, CompilationMode

    hidden, intermediate, chunk = shape
    eager_cfg = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE, custom_ops=["none" if smoke else "all"]
        ),
        **report["_device_kw"],
    )
    compiled_cfg = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE if smoke else CompilationMode.VLLM_COMPILE,
            custom_ops=["none"],
        ),
        **report["_device_kw"],
    )
    tag = f"h{hidden}"
    eager_mods = build(hidden, intermediate, chunk, device, eager_cfg, f"{tag}e")
    comp_mods = build(hidden, intermediate, chunk, device, compiled_cfg, f"{tag}c")
    graphs: dict[str, list] = {}
    compiled = [
        compile_module(m, backend, graphs, k)
        for m, k in zip(comp_mods, ("ref", "op0", "opc"))
    ]
    shape_report = {"cases": {}, "graphs": graphs, "phases": {}}
    report["shapes"][f"{hidden}/{intermediate}/{chunk}"] = shape_report
    measure_memory = not smoke and hidden == SHAPES[-1][0]
    with torch.inference_mode():
        for n in token_counts(chunk):
            rec = {"gates": {}, "failures": []}
            shape_report["cases"][str(n)] = rec
            x = (
                MLP.make_input(n, hidden)
                if not smoke
                else torch.randn(n, hidden, dtype=torch.bfloat16)
            )
            steps = [
                ("eager", partial(eager_step, rec, eager_mods, x, chunk)),
                (
                    "compiled",
                    partial(compiled_phase, rec, comp_mods, compiled, x, chunk),
                ),
            ]
            if measure_memory:
                memory = partial(
                    memory_phase, rec, eager_mods, compiled, x, hidden, intermediate
                )
                steps.append(("memory", partial(memory, chunk)))
            run_case(rec, steps)
            save()
        shape_report["graph_counts"] = {k: len(v) for k, v in graphs.items()}

        def structure_phase():
            op_graphs = [t for g in graphs.get("opc", []) for t in g]
            structure = {"gates": {}, "failures": []}
            shape_report["structure"] = structure
            gate(
                structure,
                "compiled:op_is_one_opaque_node",
                bool(op_graphs)
                and all(
                    sum(t.startswith("vllm.llama_hybrid_prefill_mlp") for t in g) == 1
                    and not any("mm" in t or "linear" in t for t in g)
                    for g in graphs["opc"]
                ),
                graphs=len(graphs.get("opc", [])),
            )
            gate(
                structure,
                "compiled:reference_has_no_op",
                bool(graphs.get("ref"))
                and not any("hybrid_prefill" in t for g in graphs["ref"] for t in g),
            )

        phases = {
            "structure": structure_phase,
            "recompile": lambda: recompile_phase(
                shape_report, compiled, hidden, chunk, smoke
            ),
            "multilayer": lambda: multilayer_phase(
                shape_report,
                hidden,
                intermediate,
                chunk,
                device,
                backend,
                compiled_cfg,
                smoke,
            ),
        }
        if not smoke and hidden == SHAPES[-1][0]:
            phases["cudagraph"] = lambda: cudagraph_phase(
                shape_report, compiled[2], comp_mods[2], hidden
            )
        errored = [
            n for n, c in shape_report["cases"].items() if c["status"] != "completed"
        ]
        if errored:
            execution = {"gates": {}, "failures": []}
            shape_report["execution"] = execution
            gate(execution, "all_cases_completed", False, errored_cases=errored)
            for name in phases:
                shape_report["phases"][name] = "untested"
        else:
            for name, fn in phases.items():
                try:
                    fn()
                    shape_report["phases"][name] = "completed"
                except Exception as e:
                    shape_report["phases"][name] = "execution_error"
                    execution_error(
                        shape_report.setdefault(name, {"gates": {}, "failures": []}),
                        "phase_completed",
                        e,
                    )
    save()


def failures(report) -> list[str]:
    out = []
    for key, shape in report.get("shapes", {}).items():
        out += [
            f"{key}/{n}/{f}" for n, c in shape["cases"].items() for f in c["failures"]
        ]
        for section in ("execution", "structure", "recompile", "multilayer"):
            out += [
                f"{key}/{section}/{f}"
                for f in shape.get(section, {}).get("failures", [])
            ]
        out += [
            f"{key}/cudagraph{n}/{f}"
            for n, c in shape.get("cudagraphs", {}).items()
            if isinstance(c, dict) and "failures" in c
            for f in c["failures"]
        ]
        out += [
            f"{key}/cudagraph/{f}"
            for f in shape.get("cudagraph", {}).get("failures", [])
        ]
    return out + report.get("failures", [])


def failure_category(name: str) -> str:
    """Execution failures and memory gates are kept apart from numerical ones."""
    if name.startswith("run:"):
        return "execution"
    parts = name.split("/")
    if parts[-1] in EXECUTION_GATES or parts[-1].split(":")[-1] in EXECUTION_GATES:
        return "execution"
    if parts[-1].startswith("memory:"):
        return "memory"
    for part in parts:
        for section in ("structure", "recompile", "multilayer", "cudagraph"):
            if part == section or (section == "cudagraph" and part.startswith(section)):
                return section
    return "numerical"


CATEGORIES = (
    "numerical",
    "memory",
    "structure",
    "recompile",
    "multilayer",
    "cudagraph",
    "execution",
)


def coverage(report) -> dict:
    """What ran: completed, execution_error or untested, per case and phase."""
    out = {}
    for key, shape in report.get("shapes", {}).items():
        cases = shape.get("cases", {})
        out[key] = {
            "cases_completed": sum(
                c.get("status") == "completed" for c in cases.values()
            ),
            "cases_execution_error": [
                n for n, c in cases.items() if c.get("status") != "completed"
            ],
            "case_phases_untested": {
                n: [p for p, st in c.get("phases", {}).items() if st == "untested"]
                for n, c in cases.items()
                if any(st == "untested" for st in c.get("phases", {}).values())
            },
            "shape_phases": shape.get("phases", {}),
        }
    for key in report.get("shapes_not_run", []):
        out[key] = {"shape_phases": "untested: process did not report"}
    return out


def summarize(report) -> dict:
    data = {k: v for k, v in report.items() if not k.startswith("_")}
    data["all_failures"] = failures(report)
    data["failures_by_category"] = {
        c: [f for f in data["all_failures"] if failure_category(f) == c]
        for c in CATEGORIES
    }
    data["coverage"] = coverage(report)
    return data


def run_child(shape_index: int, output: Path, smoke: bool) -> None:
    """Validate one shape in this (fresh) process and write its report."""
    import torch

    import vllm.model_executor.models.llama as llama
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    shape = (SMOKE_SHAPES if smoke else SHAPES)[shape_index]
    report = {
        "shape": list(shape),
        "pid": os.getpid(),
        "completed": False,
        "llama_origin": llama.__file__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "recompile_limit": torch._dynamo.config.recompile_limit,
        "shapes": {},
        "failures": [],
        "_device_kw": {"device_config": DeviceConfig(device="cpu")} if smoke else {},
    }
    gate_rec = {"gates": {}, "failures": []}
    gate(
        gate_rec,
        "compiled:default_recompile_limit",
        report["recompile_limit"] == DEFAULT_RECOMPILE_LIMIT,
        limit=report["recompile_limit"],
    )
    report["failures"] += gate_rec["failures"]
    report["limit_gate"] = gate_rec["gates"]

    def save():
        output.write_text(json.dumps(summarize(report), indent=2, default=str))

    if not smoke:
        assert torch.cuda.is_available() and torch.accelerator.device_count() == 1
        torch.accelerator.set_device_index(0)
        report["gpu"] = torch.cuda.get_device_name(0)
        assert "A100" in report["gpu"], report["gpu"]
    backend = "aot_eager" if smoke else "inductor"
    with (
        set_current_vllm_config(VllmConfig(**report["_device_kw"])),
        tempfile.TemporaryDirectory() as tmp,
    ):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo" if smoke else "nccl",
            distributed_init_method=f"file://{tmp}/store",
        )
        initialize_model_parallel(1, 1)
        try:
            device = "cpu" if smoke else "cuda"
            run_shape(report, shape, device, backend, smoke, save)
        except Exception as e:
            report["failures"].append(f"run: {type(e).__name__}: {e}")
            report["trace"] = traceback.format_exc()
        finally:
            report["completed"] = True
            save()
            if not smoke:
                cleanup_dist_env_and_memory()


def run_parent(output: Path, smoke: bool) -> dict:
    """Each shape in its own fresh process, so Dynamo caches never accumulate."""
    shapes = SMOKE_SHAPES if smoke else SHAPES
    report = {
        "smoke": smoke,
        "isolation": "one fresh process per shape",
        "capture_limit": CAPTURE_LIMIT,
        "thresholds_source": "validate-e1-mlp.py (frozen; not tuned to results)",
        "thresholds": dict(
            chunk_nrmse=MLP.CHUNK_NRMSE_LIMIT,
            error_ratio=MLP.ERROR_RATIO_LIMIT,
            error_floor_fraction=MLP.ERROR_FLOOR_FRACTION,
        ),
        "processes": {},
        "shapes": {},
        "shapes_not_run": [],
        "failures": [],
    }
    for i, shape in enumerate(shapes):
        key = "/".join(map(str, shape))
        child_out = output.with_name(f"{output.stem}.shape{i}.json")
        log = output.with_name(f"{output.stem}.shape{i}.log")
        child_out.unlink(missing_ok=True)
        cmd = [
            sys.executable,
            str(HERE / Path(__file__).name),
            "--output",
            str(child_out),
            "--shape-index",
            str(i),
        ] + (["--smoke"] if smoke else [])
        with open(log, "w") as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        child = json.loads(child_out.read_text()) if child_out.exists() else {}
        info = {
            k: child.get(k)
            for k in (
                "pid",
                "gpu",
                "torch_version",
                "cuda_version",
                "recompile_limit",
                "llama_origin",
                "limit_gate",
                "completed",
                "trace",
            )
        }
        info.update(exit_code=code, log=str(log))
        report["processes"][key] = info
        ok = (
            code in (0, 1)
            and child.get("completed") is True
            and key in child.get("shapes", {})
        )
        if not ok:
            report["failures"].append(f"{key}/shape_process_completed")
            report["shapes_not_run"].append(key)
        if key in child.get("shapes", {}):
            report["shapes"][key] = child["shapes"][key]
        report["failures"] += [f"{key}/{f}" for f in child.get("failures", [])]
        output.write_text(json.dumps(summarize(report), indent=2, default=str))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--shape-index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.shape_index is not None:
        run_child(args.shape_index, args.output, args.smoke)
        return
    data = summarize(run_parent(args.output, args.smoke))
    args.output.write_text(json.dumps(data, indent=2, default=str))
    failed = data["all_failures"]
    by_category = {c: f for c, f in data["failures_by_category"].items() if f}
    print(
        json.dumps(
            {
                "count": len(failed),
                "by_category": by_category,
                "coverage": data["coverage"],
            },
            indent=2,
        )
    )
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
