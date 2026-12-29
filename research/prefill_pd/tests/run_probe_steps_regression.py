# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU regression test of the probe's compile-safe step recorder.

Needs only torch (no vLLM import, no GPU):

    python research/prefill_pd/tests/run_probe_steps_regression.py

Checks that ``E1_PROBE_MODULES=0`` registers no global module hooks, that the
step recorder returns the wrapped result unchanged, writes one exec record
before the first step and one step record per call, and leaves module records
in their original format.
"""

import enum
import importlib
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch.nn.modules.module as nn_module

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class Mode(enum.IntEnum):
    NONE = 0
    VLLM_COMPILE = 3


class Graph(enum.Enum):
    NONE = 0
    FULL_AND_PIECEWISE = 1


class FakeWorker:
    def __init__(self) -> None:
        self.vllm_config = SimpleNamespace(
            model_config=SimpleNamespace(enforce_eager=False),
            compilation_config=SimpleNamespace(
                mode=Mode.VLLM_COMPILE, cudagraph_mode=Graph.FULL_AND_PIECEWISE
            ),
            get_hybrid_prefill_chunk_size=lambda: 0,
        )
        self.calls = []

    def execute_model(self, scheduler_output, extra=None):
        self.calls.append((scheduler_output, extra))
        return {"output_for": scheduler_output.total_num_scheduled_tokens}


def main() -> int:
    out_dir = tempfile.mkdtemp()
    os.environ.update(
        E1_PROBE_DIR=out_dir,
        E1_PROBE_LABEL="decode",
        E1_PROBE_MODULES="0",
        E1_PROBE_STEPS="0",  # install on the fake class below, not on vLLM's
    )
    pre = dict(nn_module._global_forward_pre_hooks)
    post = dict(nn_module._global_forward_hooks)
    sys.path.insert(0, str(SCRIPTS))
    probe = importlib.import_module("e1_worker_probe")
    assert dict(nn_module._global_forward_pre_hooks) == pre, "pre-hook registered"
    assert dict(nn_module._global_forward_hooks) == post, "hook registered"

    original = FakeWorker.execute_model
    probe.install_step_recorder(FakeWorker)
    assert FakeWorker.execute_model.__wrapped__ is original
    worker = FakeWorker()
    outputs = []
    for tokens, reqs in ((1, 1), (0, 0), (5, 3)):
        sched = SimpleNamespace(
            total_num_scheduled_tokens=tokens,
            num_scheduled_tokens={f"r{i}": 1 for i in range(reqs)},
        )
        outputs.append(worker.execute_model(sched, extra=tokens))
        assert worker.calls[-1] == (sched, tokens), "arguments not passed through"
    assert outputs == [{"output_for": 1}, {"output_for": 0}, {"output_for": 5}]

    files = os.listdir(out_dir)
    assert files == [f"decode-{os.getpid()}.jsonl"], files
    records = [json.loads(x) for x in Path(out_dir, files[0]).read_text().splitlines()]
    assert [r["kind"] for r in records] == ["exec", "step", "step", "step"], records
    ex = records[0]
    assert ex["enforce_eager"] is False and ex["hybrid_prefill_chunk_size"] == 0
    assert ex["compilation_mode"] == "VLLM_COMPILE", ex
    assert ex["cudagraph_mode"] == "FULL_AND_PIECEWISE", ex
    steps = records[1:]
    assert [(r["tokens"], r["requests"]) for r in steps] == [(1, 1), (0, 0), (5, 3)]
    assert all(r["t0"] <= r["t1"] for r in steps)
    assert all(a["t0"] <= b["t0"] for a, b in zip(steps, steps[1:]))

    probe._recorder.model_start()
    probe._recorder.model_end()
    module = json.loads(Path(out_dir, files[0]).read_text().splitlines()[-1])
    assert "kind" not in module and "mlp_rows" in module, module
    print("probe step-recorder regression passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
