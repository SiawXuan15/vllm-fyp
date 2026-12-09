# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone, inference-only E1 layer validation inside an NSCC allocation.

``--probe-root DIR`` only records import origins (used for the unchanged B0
installation). Without it, the script checks E1 origins against that B0 record,
artifact hashes and the real ``LlamaMLP`` in three independent phases per shape:
memory (measured, never gating), correctness (gating) and stage diagnostics
(report-only, including diagnostic-only cuBLAS reduction settings). Every
recoverable case failure is recorded and the run continues; a fatal CUDA error
stops all GPU work. Any gating failure exits with status 1.
"""

import argparse
import contextlib
import gc
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
import tempfile
import traceback
from pathlib import Path

# Gating thresholds, fixed before the GPU rerun that follows job 26442269.
# Justifications: research/prefill_pd/docs/e1-hybrid-prefilling.md.
# Chunked vs unchunked relative RMS difference, per region (original value).
CHUNK_NRMSE_LIMIT = 2 / 256
# Chunked error vs float64 at most twice the unchunked error, per region
# (adapted from FlashAttention's "at most twice the PyTorch error" test).
ERROR_RATIO_LIMIT = 2.0
# Floor for the ratio denominator, as a fraction of the float64 reference RMS.
ERROR_FLOOR_FRACTION = 2.0**-12
# Report-only: the original elementwise criterion that failed in job 26442269.
LEGACY_RTOL = 1e-2
LEGACY_ATOL = 1e-3
# Report-only near-zero bucket: |float64 reference| below this fraction of RMS.
NEAR_ZERO_FRACTION = 0.02
# Diagnostic-only (allow_reduced_precision, allow_splitk) for BF16 cuBLAS GEMMs.
# None keeps the production default; (True, False) is rejected by PyTorch.
REDUCTION_SETTINGS = (
    ("production_default", None),
    ("fp32_reduction_split_k_allowed", (False, True)),
    ("fp32_reduction_split_k_disallowed", (False, False)),
)
SPLIT_K_DISALLOWED = (False, False)
UNSUPPORTED_SPLIT_K_MESSAGE = (
    "torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction"
    "(..., allow_splitk=False) requires the cuBLASLt backend"
)
SHAPES = ((64, 128, 16), (4096, 14336, 4096))
ALLOCATOR_BLOCK_BYTES = 512
FLOAT64_ROW_BLOCK = 2048
DEVICE = "cuda"
FATAL_CUDA_MARKERS = (
    "CUDA error",
    "illegal memory access",
    "device-side assert",
    "unspecified launch failure",
    "CUBLAS_STATUS",
)
EXPECTED_VERSION = "0.1.dev23683+g9f38dece8.d20261125"
REQUIRED_EXTENSIONS = (
    "vllm.cumem_allocator",
    "vllm.spinloop",
    "vllm.vllm_flash_attn._vllm_fa2_C",
    "vllm.fs_io_C",
    "vllm._C_stable_libtorch",
    "vllm._moe_C_stable_libtorch",
)
# Hopper-only FlashAttention 3; vLLM guards its import and uses FA2 on A100.
OPTIONAL_EXTENSIONS = ("vllm.vllm_flash_attn._vllm_fa3_C",)
EXTENSIONS = REQUIRED_EXTENSIONS + OPTIONAL_EXTENSIONS
SOURCES = (
    "vllm",
    "vllm.envs",
    "vllm.config.vllm",
    "vllm.model_executor.models.llama",
)


class FatalCudaError(RuntimeError):
    """A CUDA error after which the context must not be used again."""


def probe_imports(root: Path) -> dict:
    """Import every module, recording its origin or error; never raises.

    Errors are stored with ``root`` replaced by ``<root>`` so that B0 and E1
    failures can be compared for identity.
    """
    origins, import_errors, origin_errors = {}, {}, {}
    for name in (*SOURCES, *EXTENSIONS):
        try:
            origin = Path(importlib.import_module(name).__file__).resolve()
        except Exception as e:
            import_errors[name] = repr(e).replace(str(root), "<root>")
            continue
        origins[name] = str(origin)
        if not origin.is_relative_to(root):
            origin_errors[name] = f"origin {origin} is outside {root}"
    return {
        "root": str(root),
        "installed_version": importlib.metadata.version("vllm"),
        "origins": origins,
        "import_errors": import_errors,
        "origin_errors": origin_errors,
    }


def evaluate_imports(e1: dict, b0: dict) -> tuple[list[str], list[str]]:
    """Return (failures, limitations) for the E1 probe given the B0 probe.

    Sources and required extensions must import from E1. An optional
    extension may fail only if B0 fails with the identical error; that is a
    recorded limitation of the installation, not an E1 failure.
    """
    failures = [f"{name}: {err}" for name, err in e1["origin_errors"].items()]
    limitations = []
    for name, err in e1["import_errors"].items():
        if name in OPTIONAL_EXTENSIONS and b0["import_errors"].get(name) == err:
            limitations.append(f"{name} unavailable in B0 and E1: {err}")
        else:
            failures.append(f"{name}: {err} (B0: {b0['import_errors'].get(name)})")
    return failures, limitations


def verify_artifacts(root: Path, base: Path) -> dict:
    manifest = {}
    for relative in (root / "e1-artifacts.paths").read_text().splitlines():
        path = Path(relative)
        assert not path.is_absolute() and ".." not in path.parts, relative
        source_digest = hashlib.sha256((base / path).read_bytes()).hexdigest()
        copied_digest = hashlib.sha256((root / path).read_bytes()).hexdigest()
        assert source_digest == copied_digest, relative
        manifest[relative] = copied_digest
    for name in EXTENSIONS:
        assert name.replace(".", "/") + ".abi3.so" in manifest, name
    return manifest


# ---------------------------------------------------------------- helpers


def token_counts(chunk_size: int) -> tuple[int, ...]:
    c = chunk_size
    return (1, c - 1, c, c + 1, 2 * c, 2 * c + 1, 2 * c + 17)


def chunk_bounds(tokens: int, chunk_size: int) -> list[tuple[int, int]]:
    return [
        (start, min(start + chunk_size, tokens))
        for start in range(0, tokens, chunk_size)
    ]


def row_regions(tokens: int, chunk_size: int) -> dict[str, tuple[int, int]]:
    """Rows in complete chunks and rows in the final partial chunk."""
    full_end = tokens // chunk_size * chunk_size
    regions = {}
    if full_end:
        regions["full_chunks"] = (0, full_end)
    if full_end < tokens:
        regions["remainder"] = (full_end, tokens)
    return regions


def gate(record: dict, name: str, passed: bool, **detail) -> None:
    record["gates"][name] = dict(passed=bool(passed), **detail)
    if not passed:
        record["failures"].append(name)


def bitwise_equal(a, b) -> bool:
    import torch

    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


def rms(t) -> float:
    return t.double().square().mean().sqrt().item()


def max_ulp_distance(a, b) -> int:
    """Largest distance between BF16 tensors in units in the last place."""
    import torch

    def ordered(t):
        bits = t.contiguous().view(torch.int16).to(torch.int32)
        return torch.where(bits < 0, -(bits & 0x7FFF), bits)

    return int((ordered(a) - ordered(b)).abs().max().item())


def legacy_stats(actual, expected) -> dict:
    """Statistics of the original assert_close(rtol=1e-2, atol=1e-3) check."""
    import torch

    a, e = actual.double(), expected.double()
    diff = (a - e).abs()
    failing = diff > LEGACY_ATOL + LEGACY_RTOL * e.abs()
    rel = torch.where(diff == 0, torch.zeros_like(diff), diff / e.abs())
    shape = tuple(diff.shape)
    return dict(
        rtol=LEGACY_RTOL,
        atol=LEGACY_ATOL,
        passed=not bool(failing.any()),
        failing_elements=int(failing.sum()),
        nonidentical_elements=int((diff != 0).sum()),
        total_elements=diff.numel(),
        max_abs_diff=diff.max().item(),
        max_abs_index=[int(i) for i in torch.unravel_index(diff.argmax(), shape)],
        max_rel_diff=rel.max().item(),
        max_rel_index=[int(i) for i in torch.unravel_index(rel.argmax(), shape)],
    )


def float64_linear(x, weight64):
    """``x @ weight.T`` in float64, in row blocks to bound memory."""
    import torch

    out = torch.empty(
        x.shape[0], weight64.shape[0], dtype=torch.float64, device=x.device
    )
    for start in range(0, x.shape[0], FLOAT64_ROW_BLOCK):
        end = start + FLOAT64_ROW_BLOCK
        out[start:end] = x[start:end].double() @ weight64.T
    return out


def float64_mlp(x, gate_up64, down64):
    """The MLP in float64 from the same BF16 inputs and weights, unrounded."""
    import torch
    import torch.nn.functional as F

    intermediate = down64.shape[1]
    out = torch.empty(x.shape, dtype=torch.float64, device=x.device)
    for start in range(0, x.shape[0], FLOAT64_ROW_BLOCK):
        end = start + FLOAT64_ROW_BLOCK
        gate_up = x[start:end].double() @ gate_up64.T
        hidden = F.silu(gate_up[:, :intermediate]) * gate_up[:, intermediate:]
        out[start:end] = hidden @ down64.T
    return out


def predicted_peaks(tokens, hidden, intermediate, chunk_size, elem=2) -> dict:
    """Theoretical incremental peak bytes of one MLP call (input excluded).

    One call holds gate_up (2I) and then activation (I) together; the down
    output (H) is allocated after gate_up is released. The chunked path adds
    its preallocated output (H) for all tokens. Allocations round up to
    ALLOCATOR_BLOCK_BYTES.
    """

    def size(rows, cols, rounded):
        n = rows * cols * elem
        if rounded:
            n = -(-n // ALLOCATOR_BLOCK_BYTES) * ALLOCATOR_BLOCK_BYTES
        return n

    def call_peak(rows, rounded):
        gate_up = size(rows, 2 * intermediate, rounded)
        act = size(rows, intermediate, rounded)
        down = size(rows, hidden, rounded)
        return act + max(gate_up, down)

    result = {}
    for rounded in (False, True):
        reference = call_peak(tokens, rounded)
        chunked = reference
        if 0 < chunk_size < tokens:
            chunked = size(tokens, hidden, rounded) + call_peak(chunk_size, rounded)
        key = "allocator_rounded" if rounded else "unrounded"
        result[key] = dict(reference=reference, chunked=chunked)
    return result


def is_unsupported_split_k_disable(error: BaseException, setting) -> bool:
    """The exact error PyTorch raises for allow_splitk=False on the cuBLAS backend.

    Observed verbatim in job 26443446 (PyTorch names the FP16 flag even when the
    BF16 flag is set). Anything else, including any CUDA error, is not matched.
    """
    return (
        setting == SPLIT_K_DISALLOWED
        and type(error) is RuntimeError
        and str(error).splitlines()[:1] == [UNSUPPORTED_SPLIT_K_MESSAGE]
    )


def is_fatal(error: BaseException) -> bool:
    import torch

    if isinstance(error, torch.OutOfMemoryError):
        return False
    if isinstance(error, getattr(torch, "AcceleratorError", ())):
        return True
    return any(marker in str(error) for marker in FATAL_CUDA_MARKERS)


@contextlib.contextmanager
def recoverable(record: dict, name: str):
    """Record a recoverable failure and continue; escalate fatal CUDA errors."""
    import torch

    try:
        yield
    except FatalCudaError:
        raise
    except Exception as e:
        record.setdefault("errors", []).append(
            dict(phase=name, error=traceback.format_exc())
        )
        record["failures"].append(f"{name}_error")
        if is_fatal(e):
            record["fatal"] = True
            raise FatalCudaError(f"{name}: {e!r}") from e
        gc.collect()
        if isinstance(e, torch.OutOfMemoryError):
            torch.accelerator.empty_cache()


def bf16_reduction_flags() -> tuple[bool, bool]:
    import torch

    matmul = torch.backends.cuda.matmul
    return (
        matmul.allow_bf16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction_split_k,
    )


@contextlib.contextmanager
def diagnostic_bf16_reduction(setting):
    """Temporarily change the BF16 reduction setting; always restore it."""
    import torch

    saved = bf16_reduction_flags()
    if setting is not None:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = setting
    try:
        yield bf16_reduction_flags()
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved
        if bf16_reduction_flags() != saved:
            raise FatalCudaError(f"could not restore BF16 reduction flags {saved}")


def cuda_kernel_names(fn) -> list[str] | str:
    import torch
    from torch.profiler import ProfilerActivity, profile

    try:
        fn()
        torch.accelerator.synchronize()
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.accelerator.synchronize()
        return sorted(
            {
                event.name
                for event in prof.events()
                if event.device_type == torch.autograd.DeviceType.CUDA
            }
        )
    except FatalCudaError:
        raise
    except Exception as e:
        if is_fatal(e):
            raise
        return f"profiler unavailable: {e!r}"


# ---------------------------------------------------------------- phases


def build_modules(hidden, intermediate, chunk_size):
    import torch

    from vllm.model_executor.models.llama import LlamaMLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    assert "hybrid_prefill_chunk_size" in inspect.signature(LlamaMLP).parameters
    torch.manual_seed(0)
    with set_default_torch_dtype(torch.bfloat16), torch.device(DEVICE):
        reference = LlamaMLP(hidden, intermediate, "silu")
        chunked = LlamaMLP(
            hidden, intermediate, "silu", hybrid_prefill_chunk_size=chunk_size
        )
        reference.gate_up_proj.weight.normal_(std=1 / math.sqrt(hidden))
        reference.down_proj.weight.normal_(std=1 / math.sqrt(intermediate))
        chunked.load_state_dict(reference.state_dict())
    assert reference.hybrid_prefill_chunk_size == 0
    assert chunked.hybrid_prefill_chunk_size == chunk_size
    return reference, chunked


def make_input(tokens, hidden):
    import torch

    generator = torch.Generator(device=DEVICE).manual_seed(tokens)
    return torch.randn(
        tokens,
        hidden,
        device=DEVICE,
        dtype=torch.bfloat16,
        generator=generator,
    )


def measure_memory(record, reference, chunked, x) -> None:
    """Warmed, hook-free incremental peaks; outputs released between calls."""
    import torch

    def incremental_peak(module):
        torch.accelerator.synchronize()
        before = torch.accelerator.memory_allocated()
        torch.accelerator.reset_peak_memory_stats()
        out = module(x)
        torch.accelerator.synchronize()
        peak = torch.accelerator.max_memory_allocated() - before
        del out
        return peak

    # Warm both paths (cuBLAS workspaces/heuristics) before measuring.
    reference(x)
    chunked(x)
    record["memory_measured_bytes"] = dict(
        reference=incremental_peak(reference), chunked=incremental_peak(chunked)
    )


def record_sizes(module, sizes):
    return module.register_forward_pre_hook(
        lambda layer, args: sizes.append(args[0].shape[0])
    )


def check_correctness(record, reference, chunked, x, chunk_size, weights64):
    import torch

    tokens = x.shape[0]
    saved = x.clone()
    sizes: dict[str, list[int]] = {
        key: [] for key in ("ref_gate", "ref_down", "gate", "down")
    }
    handles = [
        record_sizes(reference.gate_up_proj, sizes["ref_gate"]),
        record_sizes(reference.down_proj, sizes["ref_down"]),
        record_sizes(chunked.gate_up_proj, sizes["gate"]),
        record_sizes(chunked.down_proj, sizes["down"]),
    ]
    try:
        expected = reference(x)
        actual = chunked(x)
    finally:
        for handle in handles:
            handle.remove()
    torch.accelerator.synchronize()
    record["projection_sizes"] = sizes

    expected_sizes = [end - start for start, end in chunk_bounds(tokens, chunk_size)]
    gate(
        record,
        "reference_single_call",
        sizes["ref_gate"] == sizes["ref_down"] == [tokens],
    )
    gate(
        record,
        "chunked_projection_sizes",
        sizes["gate"] == sizes["down"] == expected_sizes,
        expected=expected_sizes,
    )
    gate(
        record,
        "output_layout",
        actual.shape == x.shape
        and actual.dtype == x.dtype
        and actual.device == x.device
        and actual.is_contiguous()
        and not actual.requires_grad,
    )
    gate(
        record,
        "independent_output_storage",
        actual.untyped_storage().data_ptr()
        not in (x.untyped_storage().data_ptr(), expected.untyped_storage().data_ptr()),
    )
    gate(record, "input_preserved", bitwise_equal(x, saved))
    gate(
        record,
        "finite_outputs",
        bool(torch.isfinite(expected).all() and torch.isfinite(actual).all()),
    )
    record["legacy_assert_close_whole_tensor"] = legacy_stats(actual, expected)

    if tokens <= chunk_size:
        # Both paths make one identical call: exact equality, never relaxed.
        gate(record, "below_threshold_bitwise_equal", bitwise_equal(actual, expected))
        return

    # Same-size control: each chunk must equal the unmodified MLP run on that
    # chunk alone. Exactness first requires the reference to be repeatable.
    bounds = chunk_bounds(tokens, chunk_size)
    deterministic = bitwise_equal(reference(x), expected)
    controls = []
    for start, end in bounds:
        control = reference(x[start:end])
        deterministic &= bitwise_equal(reference(x[start:end]), control)
        controls.append(bitwise_equal(actual[start:end], control))
    gate(record, "reference_repeat_bitwise_deterministic", deterministic)
    gate(
        record,
        "same_size_control_bitwise_equal",
        deterministic and all(controls),
        per_chunk=controls,
        evaluable=deterministic,
    )

    exact = float64_mlp(x, *weights64)
    gate(record, "finite_float64_reference", bool(torch.isfinite(exact).all()))
    record["regions"] = {}
    for region, (start, end) in row_regions(tokens, chunk_size).items():
        metrics = record["regions"][region] = dict(rows=[start, end])
        a, e, r = actual[start:end], expected[start:end], exact[start:end]
        reference_rms = rms(r)

        # Chunked vs unchunked relative RMS difference.
        diff_rms = rms(a.double() - e.double())
        unchunked_rms = rms(e)
        if unchunked_rms > 0.0:
            nrmse = diff_rms / unchunked_rms
            passed = nrmse <= CHUNK_NRMSE_LIMIT
        else:
            nrmse, passed = None, diff_rms == 0.0
        metrics["chunked_vs_unchunked_nrmse"] = nrmse
        gate(
            record,
            f"{region}_chunked_vs_unchunked_nrmse",
            passed and math.isfinite(diff_rms),
            value=nrmse,
            limit=CHUNK_NRMSE_LIMIT,
        )

        # Error of each path against float64, and their ratio.
        chunked_error = rms(a.double() - r)
        unchunked_error = rms(e.double() - r)
        floor = ERROR_FLOOR_FRACTION * reference_rms
        floored = not unchunked_error > floor
        denominator = max(unchunked_error, floor)
        finite = all(
            math.isfinite(v) for v in (chunked_error, unchunked_error, reference_rms)
        )
        if denominator > 0.0:
            ratio = chunked_error / denominator
            passed = ratio <= ERROR_RATIO_LIMIT
        else:
            # Reference and unchunked output are both exactly zero.
            ratio, passed = None, chunked_error == 0.0
        metrics.update(
            float64_reference_rms=reference_rms,
            chunked_error_rms=chunked_error,
            unchunked_error_rms=unchunked_error,
            chunked_error_nrmse=chunked_error / reference_rms
            if reference_rms
            else None,
            unchunked_error_nrmse=unchunked_error / reference_rms
            if reference_rms
            else None,
            error_ratio=ratio,
            error_ratio_denominator_floored=floored,
        )
        gate(
            record,
            f"{region}_error_ratio_vs_float64",
            passed and finite,
            value=ratio,
            limit=ERROR_RATIO_LIMIT,
            denominator_floored=floored,
        )

        # Report-only diagnostics.
        chunked_abs = (a.double() - r).abs()
        unchunked_abs = (e.double() - r).abs()
        max_abs_unchunked = unchunked_abs.max().item()
        near = r.abs() < NEAR_ZERO_FRACTION * reference_rms
        metrics.update(
            legacy_assert_close=legacy_stats(a, e),
            max_ulp_chunked_vs_unchunked=max_ulp_distance(a, e),
            chunked_max_abs_error=chunked_abs.max().item(),
            unchunked_max_abs_error=max_abs_unchunked,
            max_abs_error_ratio=chunked_abs.max().item() / max_abs_unchunked
            if max_abs_unchunked > 0
            else None,
            near_zero=dict(
                threshold=NEAR_ZERO_FRACTION * reference_rms,
                elements=int(near.sum()),
                chunked_max_abs_error=chunked_abs[near].max().item()
                if near.any()
                else None,
                unchunked_max_abs_error=unchunked_abs[near].max().item()
                if near.any()
                else None,
            ),
        )
    del expected, actual, exact, saved


def stage_diagnostics(record, reference, chunked, x, chunk_size, weights64):
    """Report-only per-stage comparison under each BF16 reduction setting."""
    import torch

    gate_up64, down64 = weights64
    tokens = x.shape[0]
    bounds = chunk_bounds(tokens, chunk_size)
    regions = row_regions(tokens, chunk_size)
    remainder = regions.get("remainder")
    gate_up_correct = float64_linear(x, gate_up64).to(torch.bfloat16)

    def per_chunk(fn, inp):
        return torch.cat([fn(inp[start:end]) for start, end in bounds])

    def compare(a, b):
        return {
            region: dict(
                nonidentical=int((a[s:e] != b[s:e]).sum()),
                max_ulp=max_ulp_distance(a[s:e], b[s:e]),
            )
            for region, (s, e) in regions.items()
        }

    def gate_up(t):
        return reference.gate_up_proj(t)[0]

    def down(t):
        return reference.down_proj(t)[0]

    tail = None if remainder is None else x[remainder[0] : remainder[1]]

    def run_setting(entry: dict) -> None:
        gate_up_full = gate_up(x)
        gate_up_chunks = per_chunk(gate_up, x)
        act_full = reference.act_fn(gate_up_full)
        act_chunks = reference.act_fn(gate_up_chunks)
        down_full = down(act_full)
        down_same_input = per_chunk(down, act_full)
        down_correct = float64_linear(act_full, down64).to(torch.bfloat16)
        mlp_unchunked = reference(x)
        mlp_chunked = chunked(x)
        torch.accelerator.synchronize()
        entry.update(
            gate_up_chunked_vs_full=compare(gate_up_chunks, gate_up_full),
            gate_up_full_vs_rounded_float64=compare(gate_up_full, gate_up_correct),
            gate_up_chunked_vs_rounded_float64=compare(gate_up_chunks, gate_up_correct),
            activation_elementwise_invariant=bitwise_equal(
                per_chunk(reference.act_fn, gate_up_full), act_full
            ),
            activation_chunked_vs_full=compare(act_chunks, act_full),
            down_same_input_chunked_vs_full=compare(down_same_input, down_full),
            down_full_vs_rounded_float64=compare(down_full, down_correct),
            down_chunked_vs_rounded_float64=compare(down_same_input, down_correct),
            mlp_chunked_vs_unchunked=compare(mlp_chunked, mlp_unchunked),
            mlp_legacy_assert_close={
                region: legacy_stats(mlp_chunked[s:e], mlp_unchunked[s:e])
                for region, (s, e) in regions.items()
            },
        )
        del gate_up_full, gate_up_chunks, act_full, act_chunks
        del down_full, down_same_input, down_correct
        del mlp_unchunked, mlp_chunked
        kernels = {
            "gate_up_all_rows": cuda_kernel_names(lambda: gate_up(x)),
            "gate_up_one_full_chunk": cuda_kernel_names(
                lambda: gate_up(x[:chunk_size])
            ),
        }
        if tail is not None:
            kernels["gate_up_remainder"] = cuda_kernel_names(lambda: gate_up(tail))
        entry["cuda_kernels"] = kernels

    results = record["stage_diagnostics"] = {}
    for name, setting in REDUCTION_SETTINGS:
        entry: dict = dict(status="error")
        with recoverable(record, f"diagnostic_{name}"):
            try:
                with diagnostic_bf16_reduction(setting) as flags:
                    entry["flags_in_effect"] = list(flags)
                    run_setting(entry)
                entry["status"] = "completed"
            except RuntimeError as e:
                if not is_unsupported_split_k_disable(e, setting):
                    raise
                # Optional diagnostic the default cuBLAS backend cannot run.
                entry.update(
                    status="unsupported_optional", reason=str(e).splitlines()[0]
                )
                record["unsupported_optional_diagnostics"].append(name)
        results[name] = entry


def run_shape(report, hidden, intermediate, chunk_size, save_report) -> None:
    import torch

    reference, chunked = build_modules(hidden, intermediate, chunk_size)
    weights64 = (
        reference.gate_up_proj.weight.double(),
        reference.down_proj.weight.double(),
    )
    for tokens in token_counts(chunk_size):
        record: dict = dict(
            hidden=hidden,
            intermediate=intermediate,
            tokens=tokens,
            chunk_size=chunk_size,
            gates={},
            failures=[],
            unsupported_optional_diagnostics=[],
            memory_predicted_bytes=predicted_peaks(
                tokens, hidden, intermediate, chunk_size
            ),
        )
        report["cases"].append(record)
        x = make_input(tokens, hidden)
        # Phases are independent: memory first, before any diagnostic tensor.
        with recoverable(record, "memory"):
            measure_memory(record, reference, chunked, x)
        with recoverable(record, "correctness"):
            check_correctness(record, reference, chunked, x, chunk_size, weights64)
        if tokens > chunk_size:
            stage_diagnostics(record, reference, chunked, x, chunk_size, weights64)
        del x
        gc.collect()
        torch.accelerator.synchronize()
        print(json.dumps(record, default=str), flush=True)
        save_report()
    del reference, chunked, weights64


def run_layer_checks(report, save_report) -> None:
    import torch

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.config.compilation import (
        CompilationConfig,
        CompilationMode,
        CUDAGraphMode,
    )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )

    report["torch_version"] = torch.__version__
    report["cuda_version"] = torch.version.cuda
    report["preferred_blas_library"] = str(torch.backends.cuda.preferred_blas_library())
    report["bf16_reduction_flags_initial"] = list(bf16_reduction_flags())
    assert torch.cuda.is_available() and torch.accelerator.device_count() == 1
    # Index 0 is the sole logical device within PBS's visibility mask.
    torch.accelerator.set_device_index(0)
    report["gpu"] = torch.cuda.get_device_name(0)
    assert "A100" in report["gpu"], report["gpu"]
    config = VllmConfig(
        compilation_config=CompilationConfig(
            mode=CompilationMode.NONE,
            cudagraph_mode=CUDAGraphMode.NONE,
            custom_ops=["all"],
        )
    )
    fatal = False
    with set_current_vllm_config(config), tempfile.TemporaryDirectory() as tmp:
        try:
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                backend="nccl",
                distributed_init_method=f"file://{tmp}/store",
            )
            initialize_model_parallel(1, 1)
            with torch.inference_mode():
                for shape in SHAPES:
                    run_shape(report, *shape, save_report)
        except FatalCudaError:
            # The CUDA context may be corrupted: no further GPU work, no cleanup.
            fatal = True
            raise
        finally:
            report["bf16_reduction_flags_final"] = list(bf16_reduction_flags())
            # Keep recorded cases even if native cleanup crashes the process.
            save_report()
            if not fatal:
                cleanup_dist_env_and_memory()


def main():
    if not os.environ.get("PBS_JOBID"):
        raise RuntimeError("Run this script through validate-e1-mlp.pbs")
    if not __debug__:
        raise RuntimeError("Validation requires assertions; do not use Python -O")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--probe-root", type=Path)
    parser.add_argument("--b0-imports", type=Path)
    args = parser.parse_args()

    if args.probe_root is not None:
        report = probe_imports(args.probe_root.resolve())
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)
        assert report["installed_version"] == EXPECTED_VERSION, report
        return

    root = Path(os.environ["E1_REPO"]).resolve()
    base = Path(os.environ["B0_REPO"]).resolve()
    report = dict(
        status="failed",
        job_id=os.environ["PBS_JOBID"],
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        thresholds=dict(
            gating=dict(
                chunk_nrmse_limit=CHUNK_NRMSE_LIMIT,
                error_ratio_limit=ERROR_RATIO_LIMIT,
                error_floor_fraction=ERROR_FLOOR_FRACTION,
                exact="bitwise for chunk size 0 / tokens <= chunk, same-size "
                "control and reference repeatability",
            ),
            report_only=dict(
                legacy_rtol=LEGACY_RTOL,
                legacy_atol=LEGACY_ATOL,
                near_zero_fraction=NEAR_ZERO_FRACTION,
            ),
        ),
        cases=[],
    )

    def save_report():
        args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")

    try:
        assert args.b0_imports is not None, "--b0-imports is required"
        # Recorded first; an import failure does not prevent the layer check.
        report["imports"] = probe_imports(root)
        failures, report["limitations"] = evaluate_imports(
            report["imports"], json.loads(args.b0_imports.read_text())
        )
        report["import_failures"] = failures
        report["artifact_sha256"] = verify_artifacts(root, base)
        run_layer_checks(report, save_report)
        assert (
            report["bf16_reduction_flags_final"]
            == report["bf16_reduction_flags_initial"]
        ), "production BF16 reduction flags were not restored"
        failed_cases = [
            f"{c['hidden']}/{c['tokens']}: {c['failures']}"
            for c in report["cases"]
            if c["failures"]
        ]
        report["failed_cases"] = failed_cases
        # Recorded, never counted as passed or failed evidence.
        report["unsupported_optional_diagnostics"] = [
            f"{c['hidden']}/{c['tokens']}: {c['unsupported_optional_diagnostics']}"
            for c in report["cases"]
            if c["unsupported_optional_diagnostics"]
        ]
        assert not failures, failures
        assert not failed_cases, failed_cases
        report["status"] = "passed"
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        save_report()


if __name__ == "__main__":
    main()
