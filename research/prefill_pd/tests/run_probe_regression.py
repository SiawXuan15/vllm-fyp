# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression test of e1_worker_probe with the real E1 LlamaMLP.

Requires an environment that imports this checkout's vLLM (CPU is enough):

    TORCHDYNAMO_DISABLE=1 PYTHONPATH=$E1_REPO \\
        python research/prefill_pd/tests/run_probe_regression.py

Checks that the probe adds no worker methods, records chunk splits exactly,
ignores MLP calls outside a model forward and leaves outputs bitwise equal.
"""

import importlib
import json
import os
import sys
import tempfile
from pathlib import Path

import torch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def main() -> int:
    out_dir = tempfile.mkdtemp()
    os.environ["E1_PROBE_DIR"] = out_dir
    os.environ["E1_PROBE_LABEL"] = "prefill"
    sys.path.insert(0, str(SCRIPTS))
    probe = importlib.import_module("e1_worker_probe")
    assert not [a for a in dir(probe.E1Probe) if not a.startswith("__")]

    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.config.compilation import CompilationConfig
    from vllm.distributed import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.utils.torch_utils import set_default_torch_dtype

    _, mlp_cls, gate_up_cls = probe._resolve_classes()

    class Model(torch.nn.Module):
        def __init__(self, chunk: int):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                mlp_cls(64, 128, "silu", hybrid_prefill_chunk_size=chunk)
                for _ in range(3)
            )

        def forward(self, x):
            for layer in self.layers:
                x = x + layer(x)
            return x

    probe._classes = (Model, mlp_cls, gate_up_cls)
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"),
        compilation_config=CompilationConfig(custom_ops=["none"]),
    )
    with set_current_vllm_config(config), tempfile.TemporaryDirectory() as tmp:
        init_distributed_environment(1, 0, f"file://{tmp}/s", 0, "gloo")
        initialize_model_parallel(1, 1)
        torch.manual_seed(0)
        with set_default_torch_dtype(torch.bfloat16):
            models = (Model(16), Model(0))
        for model in models:
            for p in model.parameters():
                p.data.normal_(std=0.05)
        with torch.inference_mode():
            for model in models:
                for rows in (10, 16, 40):
                    x = torch.randn(rows, 64, dtype=torch.bfloat16)
                    plain = x.clone()
                    for layer in model.layers:
                        plain = plain + layer.forward(plain)  # bypasses hooks
                    assert torch.equal(model(x), plain), "hooks changed outputs"
            models[0].layers[0](torch.randn(40, 64, dtype=torch.bfloat16))

    files = os.listdir(out_dir)
    assert files == [f"prefill-{os.getpid()}.jsonl"], files
    text = Path(out_dir, files[0]).read_text()
    records = [json.loads(line) for line in text.splitlines()]
    assert len(records) == 6, len(records)
    expected = [
        (16, 10, 0, [10]),
        (16, 16, 0, [16]),
        (16, 40, 3, [16, 16, 8]),
        (0, 10, 0, [10]),
        (0, 16, 0, [16]),
        (0, 40, 0, [40]),
    ]
    for r, (chunk, rows, chunked, first) in zip(records, expected):
        assert r["chunk_sizes"] == [chunk] and r["mlp_rows"] == [rows], r
        assert r["chunked_calls"] == chunked and r["gate_up_rows_first"] == first, r
        assert r["mlp_layers"] == 3 and r["mlp_order_sequential"], r
        assert r["unchunked_over_limit"] == 0 and r["max_gate_up_rows"] == max(first)
    print("probe regression passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
