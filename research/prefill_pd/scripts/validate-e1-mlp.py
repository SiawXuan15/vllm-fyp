# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone, inference-only E1 layer validation inside an NSCC allocation.

``--probe-root DIR`` only records import origins (used for the unchanged B0
installation). Without it, the script checks E1 origins against that B0 record,
artifact hashes and the real ``LlamaMLP`` against the disabled path, and fails
if any check fails.
"""

import argparse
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

# Fixed before execution; see e1-hybrid-prefilling.md. One BF16 ulp at |v| is
# at most 2**-7 * |v| < RTOL * |v|; ATOL bounds pre-rounding drift near zero.
RTOL = 1e-2
ATOL = 1e-3
NRMSE_LIMIT = 2 / 256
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
SHAPES = ((64, 128, 16), (4096, 14336, 4096))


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


def record_sizes(module, sizes):
    return module.register_forward_pre_hook(
        lambda layer, args: sizes.append(args[0].shape[0])
    )


def check_shape(hidden, intermediate, chunk_size, results):
    import torch

    from vllm.model_executor.models.llama import LlamaMLP
    from vllm.utils.torch_utils import set_default_torch_dtype

    assert "hybrid_prefill_chunk_size" in inspect.signature(LlamaMLP).parameters
    torch.manual_seed(0)
    with set_default_torch_dtype(torch.bfloat16), torch.device("cuda"):
        reference = LlamaMLP(hidden, intermediate, "silu")
        chunked = LlamaMLP(
            hidden, intermediate, "silu", hybrid_prefill_chunk_size=chunk_size
        )
        reference.gate_up_proj.weight.normal_(std=1 / math.sqrt(hidden))
        reference.down_proj.weight.normal_(std=1 / math.sqrt(intermediate))
        chunked.load_state_dict(reference.state_dict())
    assert reference.hybrid_prefill_chunk_size == 0
    assert chunked.hybrid_prefill_chunk_size == chunk_size

    for tokens in (
        1,
        chunk_size - 1,
        chunk_size,
        chunk_size + 1,
        2 * chunk_size,
        2 * chunk_size + 17,
    ):
        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16)
        saved = x.clone()
        # Warm both shapes before recording allocator peaks or projection sizes.
        reference(x)
        chunked(x)
        torch.accelerator.synchronize()
        torch.testing.assert_close(x, saved, rtol=0, atol=0)
        sizes = {key: [] for key in ("ref_gate", "ref_down", "gate", "down")}
        handles = [
            record_sizes(reference.gate_up_proj, sizes["ref_gate"]),
            record_sizes(reference.down_proj, sizes["ref_down"]),
            record_sizes(chunked.gate_up_proj, sizes["gate"]),
            record_sizes(chunked.down_proj, sizes["down"]),
        ]
        try:
            before = torch.accelerator.memory_allocated()
            torch.accelerator.reset_peak_memory_stats()
            expected = reference(x)
            torch.accelerator.synchronize()
            reference_peak = torch.accelerator.max_memory_allocated() - before
            torch.testing.assert_close(x, saved, rtol=0, atol=0)
            before = torch.accelerator.memory_allocated()
            torch.accelerator.reset_peak_memory_stats()
            actual = chunked(x)
            torch.accelerator.synchronize()
            chunked_peak = torch.accelerator.max_memory_allocated() - before
        finally:
            for handle in handles:
                handle.remove()

        error = actual.float() - expected.float()
        rms = expected.float().square().mean().sqrt().item()
        nrmse = error.square().mean().sqrt().item() / max(rms, 1e-12)
        record = dict(
            hidden=hidden,
            intermediate=intermediate,
            tokens=tokens,
            chunk_size=chunk_size,
            projection_sizes=sizes,
            max_abs_error=error.abs().max().item(),
            mismatched_elements=int((error != 0).sum().item()),
            reference_rms=rms,
            nrmse=nrmse,
            reference_incremental_peak_bytes=reference_peak,
            chunked_incremental_peak_bytes=chunked_peak,
        )
        results.append(record)
        print(json.dumps(record), flush=True)

        expected_sizes = [
            min(chunk_size, tokens - start) for start in range(0, tokens, chunk_size)
        ]
        assert sizes["ref_gate"] == sizes["ref_down"] == [tokens], record
        assert sizes["gate"] == sizes["down"] == expected_sizes, record
        assert actual.shape == x.shape and actual.dtype == x.dtype
        assert actual.device == x.device and actual.is_contiguous()
        x_storage = x.untyped_storage().data_ptr()
        assert actual.untyped_storage().data_ptr() not in (
            x_storage,
            expected.untyped_storage().data_ptr(),
        )
        assert not actual.requires_grad
        torch.testing.assert_close(x, saved, rtol=0, atol=0)
        assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
        # A single call on both paths runs identical kernels: require bit equality.
        exact = tokens <= chunk_size
        torch.testing.assert_close(
            actual, expected, rtol=0 if exact else RTOL, atol=0 if exact else ATOL
        )
        assert nrmse <= NRMSE_LIMIT, record
        # Both modules are reused, so release outputs before the next case.
        del x, saved, expected, actual, error


def run_layer_checks(report, save_report):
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
                    check_shape(*shape, report["cases"])
        finally:
            # Keep recorded cases even if native cleanup crashes the process.
            save_report()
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
        rtol=RTOL,
        atol=ATOL,
        nrmse_limit=NRMSE_LIMIT,
        cases=[],
    )

    def save_report():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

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
        assert not failures, failures
        report["status"] = "passed"
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        save_report()


if __name__ == "__main__":
    main()
