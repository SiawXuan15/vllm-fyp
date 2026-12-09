# E1: initial MLP hybrid prefill prototype

This is a model-level prototype inspired by PrefillOnly, not a completed
reproduction. It chunks only the Llama MLP along the tokens presented to a
forward pass. Attention still receives the complete scheduled batch; scheduler
chunked prefill and full KV-cache retention remain unchanged.

## Activation and limits

Set `VLLM_HYBRID_PREFILL_CHUNK_SIZE=4096` in the prefill worker's environment.
The default is `0` (disabled). Negative or non-integer values are invalid.
Only a configured KV connector with producer-only role activates the feature.
Standalone, consumer and `kv_both` workers ignore a positive value.
Set the decoder's value explicitly to `0` in experiments.

Active configurations require native unquantized BF16 `LlamaForCausalLM`,
tensor and pipeline parallel sizes of 1, and `--enforce-eager`.
Model-class overrides, pooling, LoRA and speculative decoding are unsupported.
Unsupported active configurations
raise an error. Roles describe deployment intent: a producer must actually be
dedicated to prefilling; the implementation does not classify individual tokens.

Each chunk runs the existing gate/up projection, `maybe_fused_act_quant`, and
down projection. Results are copied into a separately preallocated output.
There is no input reuse or output concatenation. Disabled execution and inputs
no larger than the chunk size use the original MLP operation sequence.

No attention projections, scheduler changes, KV discarding, sampler shortcuts
or compilation support are included. The existing B0 launcher and source
integrity checks are preserved; they intentionally reject this modified source.
Use a separately reviewed E1 launch procedure on NSCC, not a bypass of B0 checks.

## Correctness tests

The MLP contract is `[tokens, hidden] -> [tokens, hidden]`, preserving token order
and the input tensor. Tests cover disabled execution, below/at/above the chunk
boundary, exact multiples, and a partial final chunk. They use real layers,
single-rank distributed initialization and identical weights. BF16 comparisons
use fixed tolerances (`rtol=1e-2`, `atol=1e-3`); unchanged paths require exact
agreement. These tolerances must not be widened to hide failures.

Configuration tests cover worker roles, invalid sizes and supported/unsupported
settings. A real `LLM` runner test verifies that a positive flag does not alter
standalone generation. The new model tests carry `core_model`, selected by the
existing language-model Buildkite step. Enabled end-to-end PDD validation is
still required; layer tests and standalone non-activation do not establish it.

Run in an existing compatible environment:

```bash
.venv/bin/python -m pytest tests/test_envs.py tests/test_config.py -k hybrid_prefill -v
.venv/bin/python -m pytest tests/models/language/generation/test_llama_hybrid_prefill.py -v
```

The model tests require a GPU runtime; the generation test also requires access
to Llama-3.2-1B-Instruct weights. Mac syntax/lint checks cannot validate CUDA
execution, NIXL transfer or BF16 numerical agreement.

## Proposed NSCC validation

Do not submit jobs until approved. Freeze code, model/tokenizer revisions,
dependencies, datasets and arrival traces. Start with matched eager execution
for B0 and E1. Keep the decoder's configuration fixed in each comparison.

1. Run the focused tests, then compare actual Llama-3.1-8B PDD generation with
   E1 disabled/enabled. Confirm NIXL transfers and continuation for 128 tokens.
   Compare greedy tokens and logprobs; investigate differences from changed GEMM
   shapes rather than treating a successful HTTP response as sufficient.
2. Cover inputs around 4096 and 8192 tokens, remainder chunks, long contexts,
   shared-prefix hits and concurrent requests. Check ordering, transfer errors,
   truncation and preemptions. Include decoder-layer residual comparisons in
   diagnostic runs before considering any future in-place reuse.
3. Measure synchronized allocator peaks in isolated profiling runs. Record
   startup activation estimates, available KV bytes/blocks and runtime peaks
   separately from device-wide memory samples. Keep E1 enabled during normal
   startup profiling; do not substitute dummy KV blocks or bypass profiling.
4. Compare B0 (8192/disabled), B0-large (65536/disabled), E1-small (8192/4096)
   and E1-large (65536/4096). These budgets apply only to the prefill worker.
   Measure feasibility rather than assuming either large-budget outcome.
5. Sweep supported input lengths within the 65536 total context limit, leaving
   room for output. Collect TTFT, TPOT, JCT, throughput, failures and KV pressure
   with repeated matched runs. Keep final output length at 128 pending evaluation
   of diagnostic job 26441526.pbs101.

## Risks and unverified claims

The full input, residual and output buffers remain live. Expanded MLP tensors
are bounded by chunk size, but attention or another allocation can determine
the overall peak. Copies and additional GEMM launches may reduce throughput.
Allocator caching can obscure savings in device-wide measurements. Increased
startup KV capacity is an outcome to measure, not a guaranteed improvement.

Different GEMM shapes can change BF16 rounding and greedy outputs. Quantization
is deliberately unsupported even though the existing activation helper remains
intact. Compilation needs separate dynamic-shape and cache-key work before it
can be enabled. No GPU correctness, memory savings or performance results are
claimed by this implementation document.

## Review findings and NSCC commands

Configuration validation runs after eager-mode resolution and KV-role
normalization, and is repeated when constructing each Llama decoder layer.
Local subprocesses inherit the exported environment; Ray copies registered
variables and the `VLLM_` prefix unless explicitly excluded by local settings.
Set the flag before starting the server, not after worker initialization.

The normal startup path is `determine_available_memory` -> `profile_run` ->
`_dummy_run(max_num_batched_tokens)` -> the loaded model. Thus MLP chunking is
also active during profiling when the token count exceeds the chunk size.
The runner uses inference mode, so no autograd graph retains earlier chunks.
The temporary down-projection output is released after its slice copy; allocator
reserved memory may remain high without indicating live tensors. No explicit
per-chunk synchronization or `empty_cache` is needed.

These changes require no new CUDA operators or ABI changes. An existing compatible
editable installation can run them without a CUDA rebuild. A separate checkout
does not automatically inherit the baseline installation's extensions or editable
mapping. Verify both Python module origins and extension import before proceeding;
do not change the baseline installation to make this check pass. For a separate
worktree, use the checked artifact-copy procedure below before this check.

Run the following only inside an approved NSCC GPU allocation, after making the
reviewed source available there. Set these paths to existing resources:

```bash
export E1_REPO=/absolute/path/to/vllm-e1
export E1_PY=/absolute/path/to/existing/.venv/bin/python
export MODEL=/absolute/path/to/pinned/llama-3.1-8b/snapshot
export DATASET=/absolute/path/to/validated/wl2.json
export ARRIVALS=/absolute/path/to/frozen/wl2-arrivals.json
cd "$E1_REPO"

"$E1_PY" - <<'PY'
import importlib
import os
from pathlib import Path
import torch

root = Path(os.environ["E1_REPO"]).resolve()
for name in ("vllm.envs", "vllm.config.vllm", "vllm.model_executor.models.llama"):
    module = importlib.import_module(name)
    origin = Path(module.__file__).resolve()
    print(name, origin)
    assert origin.is_relative_to(root), "Wrong Python checkout; stop here"
extension = importlib.import_module("vllm._C")
assert Path(extension.__file__).resolve().is_relative_to(root)
print("CUDA extension:", extension.__file__)
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
assert torch.cuda.is_available()
assert torch.cuda.device_count() == 2
PY

VLLM_HYBRID_PREFILL_CHUNK_SIZE=0 "$E1_PY" -m pytest \
  tests/test_envs.py tests/test_config.py -k hybrid_prefill -v
CUDA_VISIBLE_DEVICES=0 VLLM_HYBRID_PREFILL_CHUNK_SIZE=0 "$E1_PY" -m pytest \
  tests/models/language/generation/test_llama_hybrid_prefill.py \
  -k test_mlp_preserves_tokens_and_input -v
```

The standalone generation test additionally needs existing Llama-3.2-1B-Instruct
weights; run it only if those weights are available, without downloading them:

```bash
HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 "$E1_PY" -m pytest \
  tests/models/language/generation/test_llama_hybrid_prefill.py \
  -k test_standalone_generation_ignores_hybrid_prefill -v
```

For matched eager PDD validation, use the following explicit commands instead of
altering `serve-b0.sh`. Run each worker and the proxy in its own terminal on the
same allocated node, with the path variables above exported in each terminal.
Start with `PREFILL_BUDGET=8192` and `CHUNK_SIZE=0`, then restart all three
processes for `CHUNK_SIZE=4096`. Keep decoder arguments identical.

```bash
export PREFILL_BUDGET=8192
export CHUNK_SIZE=0
export UCX_NET_DEVICES=all
export UCX_TLS=all

# Terminal 1: producer
CUDA_VISIBLE_DEVICES=0 VLLM_NIXL_SIDE_CHANNEL_PORT=5600 \
VLLM_HYBRID_PREFILL_CHUNK_SIZE="$CHUNK_SIZE" \
"$E1_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --tokenizer "$MODEL" --served-model-name b0 --dtype bfloat16 \
  --max-model-len 65536 --max-num-batched-tokens "$PREFILL_BUDGET" \
  --max-num-seqs 64 --gpu-memory-utilization 0.90 \
  --enable-prefix-caching --enable-chunked-prefill --scheduling-policy fcfs \
  --seed 0 --enforce-eager --port 8100 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_load_failure_policy":"fail"}'

# Terminal 2: consumer
CUDA_VISIBLE_DEVICES=1 VLLM_NIXL_SIDE_CHANNEL_PORT=5601 \
VLLM_HYBRID_PREFILL_CHUNK_SIZE=0 \
"$E1_PY" -m vllm.entrypoints.cli.main serve "$MODEL" \
  --tokenizer "$MODEL" --served-model-name b0 --dtype bfloat16 \
  --max-model-len 65536 --max-num-batched-tokens 8192 \
  --max-num-seqs 64 --gpu-memory-utilization 0.90 \
  --enable-prefix-caching --enable-chunked-prefill --scheduling-policy fcfs \
  --seed 0 --enforce-eager --port 8200 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_load_failure_policy":"fail"}'

# Terminal 3: proxy
"$E1_PY" tests/v1/kv_connector/nixl_integration/toy_proxy_server.py \
  --port 8192 --prefiller-hosts localhost --prefiller-ports 8100 \
  --decoder-hosts localhost --decoder-ports 8200
```

In terminal 4, after all services report ready:

```bash
curl --fail http://localhost:8100/health
curl --fail http://localhost:8200/health
curl --fail http://localhost:8192/healthcheck

export RESULT_DIR=/absolute/path/to/new/e1-validation-run
set -euo pipefail
test ! -e "$RESULT_DIR"
mkdir "$RESULT_DIR"
git rev-parse HEAD > "$RESULT_DIR/commit.txt"
git diff > "$RESULT_DIR/changes.patch"
git status --short > "$RESULT_DIR/status.txt"
"$E1_PY" research/prefill_pd/workloads/benchmark_pdd.py \
  --dataset "$DATASET" --arrivals "$ARRIVALS" \
  --output "$RESULT_DIR/result.json" --model b0 --output-len 128
"$E1_PY" research/prefill_pd/analysis/analyze_results.py \
  --results "$RESULT_DIR/result.json"
```

Preserve worker/proxy stdout and stderr separately for each run. This client
validates stream completion and output length; it is not a numerical-equivalence
test and is not a replacement for logprob comparison or model evaluation.
Run the same saved requests against B0 and E1 and investigate token/logprob
differences before performance claims. Repeat with prefill budget 65536 only
after small-budget correctness passes. Input lengths must leave room for 128
output tokens under the 65536 context limit. Do not override KV cache memory
bytes when comparing the startup-derived KV capacities.

## Deploy into a separate NSCC worktree without rebuilding

This procedure uses the existing interpreter and dependencies without changing
their editable-install mapping. It copies generated build artifacts into E1,
then selects E1 with a process-local `PYTHONPATH`. B0 source and its environment
are not modified. Fresh processes are required; do not reuse a running B0 Python
process. Do not run `pip install -e`, build commands or job submission commands.

First confirm from the NSCC build record that the existing binaries were built
for pinned commit `b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0` and the interpreter's
current PyTorch/CUDA environment. Source equality alone cannot establish binary
provenance. If provenance or any check below fails, stop rather than rebuilding.
The actual NSCC installation has not been inspected remotely.

Set `E1_COMMIT` to the full pushed commit hash supplied with this handover.
Adjust `B0_REPO` if the existing NSCC checkout is not `~/vllm`.

```bash
set -euo pipefail
export B0_REPO="$HOME/vllm"
export E1_REPO="$HOME/vllm-e1"
export E1_PY="$B0_REPO/.venv/bin/python"
export PIN=b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0
: "${E1_COMMIT:?Set the full pushed E1 commit hash}"
test -x "$E1_PY"
test ! -e "$E1_REPO"
git -C "$B0_REPO" fetch origin feat/e1-hybrid-prefilling
test "$(git -C "$B0_REPO" rev-parse FETCH_HEAD)" = "$E1_COMMIT"
git -C "$B0_REPO" diff --exit-code "$PIN" -- \
  vllm csrc cmake rust requirements CMakeLists.txt setup.py pyproject.toml
git -C "$B0_REPO" worktree add --detach "$E1_REPO" "$E1_COMMIT"

# Probe the existing editable mapping outside either checkout.
(
  cd /tmp
  env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 "$E1_PY" - <<'PY'
import os
from pathlib import Path
import torch
import vllm
import vllm._C

expected = Path(os.environ["B0_REPO"]).resolve() / "vllm"
assert Path(vllm.__file__).resolve().parent == expected, "Unexpected B0 mapping"
print("B0 package:", vllm.__file__)
print("B0 extension:", vllm._C.__file__)
print("Runtime:", torch.__version__, torch.version.cuda)
PY
)

PYTHONDONTWRITEBYTECODE=1 "$E1_PY" - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

base = Path(os.environ["B0_REPO"]).resolve()
target = Path(os.environ["E1_REPO"]).resolve()
changed = subprocess.check_output([
    "git", "-C", str(base), "diff", "--name-only", os.environ["PIN"],
    os.environ["E1_COMMIT"], "--", "vllm", "csrc", "cmake", "rust",
    "requirements", "CMakeLists.txt", "setup.py", "pyproject.toml",
], text=True).splitlines()
assert set(changed) == {
    "vllm/envs.py", "vllm/config/vllm.py", "vllm/model_executor/models/llama.py"
}, changed
generated_packages = (
    "vllm/vllm_flash_attn/", "vllm/third_party/triton_kernels/",
    "vllm/third_party/deep_gemm/", "vllm/third_party/fmha_sm100/",
    "vllm/third_party/tml_fa4/",
)
candidates = set()
for extra in ([], ["--ignored"]):
    output = subprocess.check_output([
        "git", "-C", str(base), "ls-files", "--others", "--exclude-standard",
        *extra, "-z", "--", "vllm",
    ])
    candidates.update(p.decode() for p in output.split(b"\0") if p)
manifest = {}
for relative in sorted(candidates):
    source = base / relative
    if "__pycache__" in source.parts or source.suffix == ".pyc":
        continue
    if not (".so" in source.name or relative == "vllm/_version.py"
            or relative.startswith(generated_packages)):
        continue
    assert source.is_file(), source
    destination = target / relative
    assert not destination.exists(), destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination, follow_symlinks=True)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    assert hashlib.sha256(destination.read_bytes()).hexdigest() == digest
    manifest[relative] = digest
assert any(Path(p).name.startswith("_C.") for p in manifest), "No CUDA extension"
(target / "e1-build-artifacts.json").write_text(json.dumps(manifest, indent=2))
print(f"Copied and hashed {len(manifest)} generated files")
PY

cd "$E1_REPO"
export PYTHONPATH="$E1_REPO"
export PYTHONDONTWRITEBYTECODE=1
```

Run the module-origin/CUDA preflight above before any tests or servers. Export
these same `PYTHONPATH`, `E1_PY` and `E1_REPO` values in every E1 terminal and
worker launch. Confirm `vllm._C.__file__` is inside E1 as well. Generated artifacts
and the manifest are deployment-only files; do not commit them. No `.venv`
symlink or package installation is needed. To run B0, use its original shell
environment with `PYTHONPATH` unset; the existing editable mapping remains B0.
