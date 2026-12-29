# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Passive E1 activation recorder for correctness validation only.

Loaded through ``--worker-extension-cls e1_worker_probe.E1Probe``. Importing
the module in the worker process registers global module hooks that append
one JSON line per ``LlamaForCausalLM`` forward pass to
``$E1_PROBE_DIR/<label>-<pid>.jsonl``. The extension class adds no worker
methods, so no RPC surface is exposed. The hooks never modify inputs or
outputs. Do not load this module in performance benchmarks.

Module hooks are registered unless ``E1_PROBE_MODULES=0``. A compiled worker
must disable them: Dynamo may try to trace their side effects while
compiling, and compiled code and CUDA graph replay do not run per-layer hooks,
so their records would be incomplete. ``E1_PROBE_STEPS=1`` additionally
wraps ``Worker.execute_model``, outside the compiled model, and appends one
``{"kind": "step"}`` record per scheduler step with its scheduled token count,
plus one ``{"kind": "exec"}`` record with the worker's resolved execution mode.
Module records keep their original format (no ``kind`` key).

``E1_PROBE_OP=1`` (compiled prefill worker with ``VLLM_HYBRID_PREFILL_IMPL=op``
only) wraps the custom op's Python body, ``LlamaMLP.hybrid_prefill_forward``,
and the ``LlamaMLP._forward`` calls it makes. Compiled graphs call that body
as an opaque op, so Dynamo never traces the wrappers; CUDA-graph replays skip
it, so replayed batches have no op records. One ``{"kind": "op_forward"}``
record is appended per model forward that ran the op (all layers), and pending
records are flushed at every scheduler-step boundary.
"""

import json
import os
import time

import torch.nn.modules.module as nn_module

_OUT_DIR = os.environ.get("E1_PROBE_DIR")
_LABEL = os.environ.get("E1_PROBE_LABEL", "worker")
_MODULES = os.environ.get("E1_PROBE_MODULES", "1") != "0"
_STEPS = os.environ.get("E1_PROBE_STEPS", "0") == "1"
_OP = os.environ.get("E1_PROBE_OP", "0") == "1"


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


class _OpRecorder:
    """Per-forward summary of custom-op calls; a new forward starts at layer 0."""

    def __init__(self) -> None:
        self.ids: dict[int, int] = {}
        self.forward: dict | None = None
        self.call: dict | None = None

    def flush(self) -> None:
        f, self.forward = self.forward, None
        if f is None:
            return
        order = f.pop("order")
        f["layers"] = len(order)
        f["order_sequential"] = bool(order) and order == list(
            range(order[0], order[0] + len(order))
        )
        f["rows"] = sorted(f["rows"])
        f["chunk_sizes"] = sorted(f["chunk_sizes"])
        f["chunkings"] = sorted(list(c) for c in f["chunkings"])
        _recorder._write(f)

    def op_start(self, module, x) -> None:
        ordinal = self.ids.setdefault(id(module), len(self.ids))
        if ordinal == 0 or self.forward is None:
            self.flush()
            self.forward = {
                "kind": "op_forward",
                "t0": time.time(),
                "calls": 0,
                "order": [],
                "rows": set(),
                "chunk_sizes": set(),
                "chunkings": set(),
                "max_chunk_rows": 0,
                "calls_outside_op": 0,
            }
        self.call = {"ordinal": ordinal, "chunks": []}
        self.forward["rows"].add(int(x.shape[0]))
        self.forward["chunk_sizes"].add(int(module.hybrid_prefill_chunk_size))

    def chunk(self, x) -> None:
        if self.call is None:
            if self.forward is not None:
                self.forward["calls_outside_op"] += 1
            return
        self.call["chunks"].append(int(x.shape[0]))

    def op_end(self) -> None:
        c, f = self.call, self.forward
        self.call = None
        if c is None or f is None:
            return
        f["calls"] += 1
        f["order"].append(c["ordinal"])
        f["chunkings"].add(tuple(c["chunks"]))
        f["max_chunk_rows"] = max(f["max_chunk_rows"], *c["chunks"], 0)
        f["t1"] = time.time()


_op_recorder = _OpRecorder()


def install_op_recorder(mlp_cls) -> None:
    """Record the custom op body of ``mlp_cls``; outputs are returned unchanged."""
    op_body, mlp_body = mlp_cls.hybrid_prefill_forward, mlp_cls._forward

    def hybrid_prefill_forward(self, x):
        _op_recorder.op_start(self, x)
        try:
            return op_body(self, x)
        finally:
            _op_recorder.op_end()

    def _forward(self, x):
        _op_recorder.chunk(x)
        return mlp_body(self, x)

    hybrid_prefill_forward.__wrapped__ = op_body
    _forward.__wrapped__ = mlp_body
    mlp_cls.hybrid_prefill_forward = hybrid_prefill_forward
    mlp_cls._forward = _forward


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


def exec_record(vllm_config) -> dict:
    """The execution mode the worker actually resolved."""
    compilation = vllm_config.compilation_config
    record = {
        "kind": "exec",
        "t0": time.time(),
        "enforce_eager": bool(vllm_config.model_config.enforce_eager),
        "compilation_mode": getattr(compilation.mode, "name", str(compilation.mode)),
        "cudagraph_mode": getattr(
            compilation.cudagraph_mode, "name", str(compilation.cudagraph_mode)
        ),
        "hybrid_prefill_chunk_size": int(vllm_config.get_hybrid_prefill_chunk_size()),
    }
    mode = getattr(vllm_config, "get_hybrid_prefill_mode", None)
    if mode is not None:
        impl, chunk = mode()
        record["hybrid_prefill_impl"] = impl
        record["hybrid_prefill_mode_chunk_size"] = int(chunk)
        record["max_cudagraph_capture_size"] = getattr(
            compilation, "max_cudagraph_capture_size", None
        )
    return record


def install_step_recorder(worker_cls) -> None:
    """Record every scheduler step of ``worker_cls.execute_model``.

    The wrapper only reads ``scheduler_output`` and returns the original
    result unchanged. Steps without scheduled tokens are recorded too.
    """
    original = worker_cls.execute_model
    state = {"exec_written": False}

    def execute_model(self, scheduler_output, *args, **kwargs):
        if not state["exec_written"]:
            state["exec_written"] = True
            _recorder._write(exec_record(self.vllm_config))
        _op_recorder.flush()
        t0 = time.time()
        output = original(self, scheduler_output, *args, **kwargs)
        _op_recorder.flush()
        _recorder._write(
            {
                "kind": "step",
                "t0": t0,
                "t1": time.time(),
                "tokens": int(scheduler_output.total_num_scheduled_tokens),
                "requests": len(scheduler_output.num_scheduled_tokens),
            }
        )
        return output

    execute_model.__wrapped__ = original
    worker_cls.execute_model = execute_model


if _OUT_DIR:
    if _MODULES:
        nn_module.register_module_forward_pre_hook(_pre_hook)
        nn_module.register_module_forward_hook(_post_hook)
    if _STEPS:
        from vllm.v1.worker.gpu_worker import Worker

        install_step_recorder(Worker)
    if _OP:
        from vllm.model_executor.models.llama import LlamaMLP

        install_op_recorder(LlamaMLP)
