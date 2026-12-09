# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Passive E1 activation recorder for correctness validation only.

Loaded through ``--worker-extension-cls e1_worker_probe.E1Probe``. Importing
the module in the worker process registers global module hooks that append
one JSON line per ``LlamaForCausalLM`` forward pass to
``$E1_PROBE_DIR/<label>-<pid>.jsonl``. The extension class adds no worker
methods, so no RPC surface is exposed. The hooks never modify inputs or
outputs. Do not load this module in performance benchmarks.
"""

import json
import os
import time

import torch.nn.modules.module as nn_module

_OUT_DIR = os.environ.get("E1_PROBE_DIR")
_LABEL = os.environ.get("E1_PROBE_LABEL", "worker")


class E1Probe:
    """Intentionally empty worker extension; see module docstring."""


class _Recorder:
    def __init__(self) -> None:
        self.file = None
        self.forward = None
        self.mlp = None
        self.mlp_ids: dict[int, int] = {}

    def _write(self, record: dict) -> None:
        if self.file is None:
            path = os.path.join(_OUT_DIR, f"{_LABEL}-{os.getpid()}.jsonl")
            self.file = open(path, "a", buffering=1, encoding="utf-8")  # noqa: SIM115
        self.file.write(json.dumps(record, separators=(",", ":")) + "\n")

    def model_start(self) -> None:
        self.forward = {
            "t0": time.time(),
            "mlp_calls": 0,
            "chunked_calls": 0,
            "unchunked_over_limit": 0,
            "chunk_sizes": set(),
            "mlp_rows": set(),
            "max_gate_up_rows": 0,
            "mlp_order": [],
            "gate_up_rows_first": None,
        }

    def model_end(self) -> None:
        f = self.forward
        self.forward = None
        if f is None:
            return
        f["t1"] = time.time()
        f["chunk_sizes"] = sorted(f["chunk_sizes"])
        f["mlp_rows"] = sorted(f["mlp_rows"])
        order = f.pop("mlp_order")
        f["mlp_layers"] = len(order)
        f["mlp_order_sequential"] = bool(order) and order == list(
            range(order[0], order[0] + len(order))
        )
        self._write(f)

    def mlp_start(self, module, x) -> None:
        ordinal = self.mlp_ids.setdefault(id(module), len(self.mlp_ids))
        self.mlp = {
            "ordinal": ordinal,
            "rows": int(x.shape[0]),
            "chunk": int(getattr(module, "hybrid_prefill_chunk_size", -1)),
            "gate_up_rows": [],
        }

    def mlp_end(self) -> None:
        m, f = self.mlp, self.forward
        self.mlp = None
        if m is None or f is None:
            return
        f["mlp_calls"] += 1
        f["mlp_order"].append(m["ordinal"])
        f["chunk_sizes"].add(m["chunk"])
        f["mlp_rows"].add(m["rows"])
        if m["gate_up_rows"]:
            f["max_gate_up_rows"] = max(f["max_gate_up_rows"], *m["gate_up_rows"])
        if len(m["gate_up_rows"]) > 1:
            f["chunked_calls"] += 1
        elif m["chunk"] > 0 and m["rows"] > m["chunk"]:
            f["unchunked_over_limit"] += 1
        if f["gate_up_rows_first"] is None:
            f["gate_up_rows_first"] = m["gate_up_rows"]


_recorder = _Recorder()
_classes: tuple | None = None


def _resolve_classes() -> tuple:
    global _classes
    if _classes is None:
        from vllm.model_executor.layers.linear import MergedColumnParallelLinear
        from vllm.model_executor.models.llama import LlamaForCausalLM, LlamaMLP

        _classes = (LlamaForCausalLM, LlamaMLP, MergedColumnParallelLinear)
    return _classes


def _pre_hook(module, args):
    model_cls, mlp_cls, gate_up_cls = _resolve_classes()
    if type(module) is model_cls:
        _recorder.model_start()
    elif type(module) is mlp_cls:
        _recorder.mlp_start(module, args[0])
    elif type(module) is gate_up_cls and _recorder.mlp is not None:
        _recorder.mlp["gate_up_rows"].append(int(args[0].shape[0]))


def _post_hook(module, args, output):
    model_cls, mlp_cls, _ = _resolve_classes()
    if type(module) is mlp_cls:
        _recorder.mlp_end()
    elif type(module) is model_cls:
        _recorder.model_end()


if _OUT_DIR:
    nn_module.register_module_forward_pre_hook(_pre_hook)
    nn_module.register_module_forward_hook(_post_hook)
