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
* memory: incremental peaks against the balanced and fixed-chunk predictions.

Thresholds come from validate-e1-mlp.py and are not changed here. Exits 1 on
any gating failure. ``--smoke`` runs the small shape on CPU with the
aot_eager backend (no CUDA graphs or memory), to test this script itself.
"""

import argparse
import importlib.util
import json
import math
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("e1_mlp", HERE / "validate-e1-mlp.py")
MLP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(MLP)

SHAPES = MLP.SHAPES
CAPTURE_LIMIT = 128
CUDAGRAPH_SIZES = (1, 8, CAPTURE_LIMIT)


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


def peak_bytes(fn, x):
    import torch

    torch.accelerator.synchronize()
    torch.accelerator.empty_cache()
    torch.accelerator.reset_peak_memory_stats()
    base = torch.accelerator.memory_allocated()
    y = fn(x)
    torch.accelerator.synchronize()
    peak = torch.accelerator.max_memory_allocated() - base
    del y
    return peak


def memory_phase(record, eager_mods, compiled, x, hidden, intermediate, chunk):
    from vllm.model_executor.models.llama import hybrid_prefill_chunk_bounds

    n = x.shape[0]
    largest = max(e - s for s, e in hybrid_prefill_chunk_bounds(n, chunk))
    balanced = MLP.predicted_peaks(n, hidden, intermediate, largest)
    fixed = MLP.predicted_peaks(n, hidden, intermediate, chunk)
    ref, _, opc = eager_mods
    measured = {
        "eager_reference": peak_bytes(ref, x),
        "eager_opc": peak_bytes(opc, x),
        "compiled_reference": peak_bytes(compiled[0], x),
        "compiled_op0": peak_bytes(compiled[1], x),
        "compiled_opc": peak_bytes(compiled[2], x),
    }
    want = balanced["allocator_rounded"]
    fixed_chunked = fixed["allocator_rounded"]["chunked"]
    record["memory"] = dict(
        measured=measured,
        predicted_balanced=balanced,
        predicted_fixed_chunk=fixed,
        largest_chunk=largest,
        eager_reduction_vs_reference=1
        - measured["eager_opc"] / measured["eager_reference"],
        compiled_reduction_vs_reference=1
        - measured["compiled_opc"] / measured["compiled_reference"],
    )
    gate(
        record,
        "memory:eager_opc_matches_balanced_prediction",
        measured["eager_opc"] == want["chunked"],
        measured=measured["eager_opc"],
        predicted=want["chunked"],
    )
    record["memory"]["compiled_opc_reduction_vs_op0"] = (
        1 - measured["compiled_opc"] / measured["compiled_op0"]
    )
    if n > chunk:
        gate(
            record,
            "memory:compiled_opc_below_compiled_op0",
            measured["compiled_opc"] < measured["compiled_op0"],
            opc=measured["compiled_opc"],
            op0=measured["compiled_op0"],
        )
    gate(
        record,
        "memory:eager_opc_not_above_fixed_chunk_prediction",
        measured["eager_opc"] <= fixed_chunked,
        measured=measured["eager_opc"],
        fixed=fixed_chunked,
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
    shape_report = {"cases": {}, "graphs": graphs}
    report["shapes"][f"{hidden}/{intermediate}/{chunk}"] = shape_report
    with torch.inference_mode():
        for n in token_counts(chunk):
            rec = {"gates": {}, "failures": []}
            shape_report["cases"][str(n)] = rec
            try:
                x = (
                    MLP.make_input(n, hidden)
                    if not smoke
                    else torch.randn(n, hidden, dtype=torch.bfloat16)
                )
                rec["bounds"] = eager_phase(rec, eager_mods, x, chunk)
                compiled_phase(rec, comp_mods, compiled, x, chunk)
                if not smoke and hidden == SHAPES[-1][0]:
                    memory_phase(
                        rec, eager_mods, compiled, x, hidden, intermediate, chunk
                    )
            except Exception as e:
                gate(
                    rec,
                    "case_completed",
                    False,
                    error=f"{type(e).__name__}: {e}",
                    trace=traceback.format_exc(),
                )
            save()
        op_graphs = [t for g in graphs.get("opc", []) for t in g]
        structure = {"gates": {}, "failures": []}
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
            not any("hybrid_prefill" in t for g in graphs.get("ref", []) for t in g),
        )
        shape_report["structure"] = structure
        recompile_phase(shape_report, compiled, hidden, chunk, smoke)
        shape_report["graph_counts"] = {k: len(v) for k, v in graphs.items()}
        if not smoke and hidden == SHAPES[-1][0]:
            cudagraph_phase(shape_report, compiled[2], comp_mods[2], hidden)
    save()


def failures(report) -> list[str]:
    out = []
    for key, shape in report.get("shapes", {}).items():
        out += [
            f"{key}/{n}/{f}" for n, c in shape["cases"].items() for f in c["failures"]
        ]
        out += [
            f"{key}/structure/{f}"
            for f in shape.get("structure", {}).get("failures", [])
        ]
        out += [
            f"{key}/recompile/{f}"
            for f in shape.get("recompile", {}).get("failures", [])
        ]
        out += [
            f"{key}/cudagraph{n}/{f}"
            for n, c in shape.get("cudagraphs", {}).items()
            for f in c["failures"]
        ]
    return out + report.get("failures", [])


def failure_category(name: str) -> str:
    """Memory gates are kept apart from numerical correctness gates."""
    if name.startswith("run:"):
        return "run"
    parts = name.split("/")
    if parts[-1].startswith("memory:"):
        return "memory"
    for part in parts:
        for section in ("structure", "recompile", "cudagraph"):
            if part == section or (section == "cudagraph" and part.startswith(section)):
                return section
    return "numerical"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    import torch

    import vllm.model_executor.models.llama as llama
    from vllm.config import DeviceConfig
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    device = "cpu" if args.smoke else "cuda"
    report = {
        "smoke": args.smoke,
        "llama_origin": llama.__file__,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "capture_limit": CAPTURE_LIMIT,
        "thresholds_source": "validate-e1-mlp.py (frozen; not tuned to results)",
        "thresholds": dict(
            chunk_nrmse=MLP.CHUNK_NRMSE_LIMIT,
            error_ratio=MLP.ERROR_RATIO_LIMIT,
            error_floor_fraction=MLP.ERROR_FLOOR_FRACTION,
        ),
        "shapes": {},
        "failures": [],
        "_device_kw": {"device_config": DeviceConfig(device="cpu")}
        if args.smoke
        else {},
    }

    def save():
        data = {k: v for k, v in report.items() if not k.startswith("_")}
        data["all_failures"] = failures(report)
        data["failures_by_category"] = {
            c: [f for f in data["all_failures"] if failure_category(f) == c]
            for c in (
                "numerical",
                "memory",
                "structure",
                "recompile",
                "cudagraph",
                "run",
            )
        }
        args.output.write_text(json.dumps(data, indent=2, default=str))

    if not args.smoke:
        assert torch.cuda.is_available() and torch.accelerator.device_count() == 1
        torch.accelerator.set_device_index(0)
        report["gpu"] = torch.cuda.get_device_name(0)
        assert "A100" in report["gpu"], report["gpu"]
    shapes = SHAPES[:1] if args.smoke else SHAPES
    backend = "aot_eager" if args.smoke else "inductor"
    from vllm.config import VllmConfig, set_current_vllm_config

    with (
        set_current_vllm_config(VllmConfig(**report["_device_kw"])),
        tempfile.TemporaryDirectory() as tmp,
    ):
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            backend="gloo" if args.smoke else "nccl",
            distributed_init_method=f"file://{tmp}/store",
        )
        initialize_model_parallel(1, 1)
        try:
            for shape in shapes:
                run_shape(report, shape, device, backend, args.smoke, save)
        except Exception as e:
            report["failures"].append(f"run: {type(e).__name__}: {e}")
            report["trace"] = traceback.format_exc()
        finally:
            save()
            if not args.smoke:
                cleanup_dist_env_and_memory()
    failed = failures(report)
    by_category = {}
    for f in failed:
        by_category.setdefault(failure_category(f), []).append(f)
    print(json.dumps({"count": len(failed), "by_category": by_category}, indent=2))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
