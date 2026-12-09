# E1: initial MLP hybrid prefill prototype

This is a model-level prototype inspired by PrefillOnly, not a completed
reproduction. Only the Llama MLP is chunked along scheduled tokens. Attention,
positions, scheduler-level chunked prefill and full KV-cache retention are
unchanged. There is no E2 scheduling, projection chunking or compilation support.

## Activation and execution

`VLLM_HYBRID_PREFILL_CHUNK_SIZE` defaults to `0` (disabled); the initial
experimental value is `4096`. Only a configured producer-only KV worker activates
it. Standalone, consumer and `kv_both` workers ignore a positive value. Negative
and non-integer values are invalid. The worker must actually be dedicated to
prefilling: a role is not a per-token phase detector.

Active configurations require native unquantized BF16 `LlamaForCausalLM`, TP=1,
PP=1 and `--enforce-eager`. Model-class overrides, pooling, LoRA and speculative
decoding are unsupported. Validation runs after eager-mode and KV-role resolution,
and again at decoder-layer construction. Set the flag before starting workers.
Local subprocesses inherit it; Ray normally copies registered `VLLM_` variables.

Each chunk runs gate/up projection, `maybe_fused_act_quant`, and down projection,
then copies into a separately preallocated output. Inputs are never overwritten;
outputs are not concatenated. Disabled execution and token counts no larger than
the chunk size use the original MLP operation sequence. Inference mode prevents
an autograd graph from retaining chunk intermediates. The temporary chunk result
is released after its copy; allocator-reserved memory need not fall immediately.

Normal startup profiling calls `profile_run` -> `_dummy_run` at the configured
token budget -> the loaded model. Chunking therefore also runs during profiling
when the token count exceeds the chunk size. This is source inspection, not a
measured NSCC result. Full input/residual/output buffers remain; attention may
still determine the overall peak. Additional launches and copies may cost time.

## Confirmed NSCC installation

| Item | Confirmed value |
| --- | --- |
| B0 checkout | `$HOME/fyp/vllm-fyp` |
| E1 worktree | `$HOME/fyp/vllm-e1` |
| vLLM interpreter | `$HOME/fyp/vllm-fyp/.venv/bin/python` |
| Environment activation | `source "$HOME/fyp/activate-build.sh"` |
| Model configuration | `source "$HOME/fyp/b0.env"` |
| Benchmark interpreter | `$HOME/.venvs/prefill-workloads/bin/python` |
| Installed version | `0.1.dev23683+g9f38dece8.d20261125` |
| Build commit | `9f38dece8` |
| Pinned upstream | `b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0` |

The user verified that the build commit's core source matches the pinned upstream
and B0 is clean. Installation logs show an editable project at the B0 path and
reuse of an existing CMake build. This is sufficient provenance to attempt reuse;
actual import compatibility is still checked inside the allocation.

The required existing artifacts are:

```text
vllm/cumem_allocator.abi3.so
vllm/spinloop.abi3.so
vllm/vllm_flash_attn/_vllm_fa3_C.abi3.so
vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so
vllm/fs_io_C.abi3.so
vllm/_C_stable_libtorch.abi3.so
vllm/_moe_C_stable_libtorch.abi3.so
```

The pinned CUDA platform imports `vllm._C_stable_libtorch`. There is no
`vllm._C` shared library in this installation; the old runbook's import and
manifest checks for it were incorrect and are superseded here. No CUDA source
or ABI change is introduced by E1. Generated FlashAttention/vendored kernel
Python files must accompany their binaries.

## Deployment: file operations only

Do not execute Python, import checks, numerical processing or GPU commands on a
login node. Do not source the activation scripts there as part of this procedure.
Do not install dependencies, rebuild, modify B0's editable mapping, or submit a
job until separately approved. Existing pytest tests remain unchanged for later
formal validation; pytest is not currently installed on NSCC.

The reviewed E1 prototype commit is `1a58bc50175d2392f77ba6d9966eab6c621df07d`.
This runbook and the three scripts are committed on top of it on
`origin/feat/e1-hybrid-prefilling` and deployed with GitHub clone/checkout (SCP
is unreliable on the NSCC connection). A document cannot name its own commit:
set `E1_COMMIT` to the full hash reported when the deployment commit was pushed.
The validation job records the checked-out hash in `commit.txt`.

E1 is a separate clone, not a `git worktree` of B0: `worktree add` and `fetch`
would write B0's `.git`. Creating it is shell/Git file work only:

```bash
export B0_REPO="$HOME/fyp/vllm-fyp"
export E1_REPO="$HOME/fyp/vllm-e1"
export E1_COMMIT=<full deployment commit hash>
# Subshell: a failure stops here without closing the login shell.
# If E1 already exists, inspect its HEAD/status instead of recreating it.
(
  set -euo pipefail
  test ! -e "$E1_REPO"
  git clone --filter=blob:none --no-checkout --branch feat/e1-hybrid-prefilling \
    https://github.com/SiawXuan15/vllm-fyp.git "$E1_REPO"
  git -C "$E1_REPO" checkout --detach "$E1_COMMIT"
  test "$(git -C "$E1_REPO" rev-parse HEAD)" = "$E1_COMMIT"
  git -C "$E1_REPO" merge-base --is-ancestor \
    1a58bc50175d2392f77ba6d9966eab6c621df07d HEAD
  git -C "$E1_REPO" cat-file -e b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0^{commit}
  test -f "$E1_REPO/research/prefill_pd/scripts/validate-e1-mlp.pbs"
)
```

Then prepare a private copy of the existing build artifacts:

```bash
GIT_OPTIONAL_LOCKS=0 git -C "$B0_REPO" status --short > "$HOME/fyp/b0-status.before"
bash "$E1_REPO/research/prefill_pd/scripts/deploy-e1-artifacts.sh"
GIT_OPTIONAL_LOCKS=0 git -C "$B0_REPO" status --short | diff "$HOME/fyp/b0-status.before" -
git -C "$E1_REPO" status --short
```

The deployment script checks compatibility before copying anything:

- B0's build inputs (`vllm`, `csrc`, `cmake`, `rust`, `requirements`,
  `CMakeLists.txt`, `setup.py`, `pyproject.toml`) must equal the pin.
- E1's non-Python build inputs must equal the pin, and E1's `vllm/` may differ
  only in `config/vllm.py`, `envs.py` and `models/llama.py`. Pure-Python changes
  cannot change the compiled extensions' ABI.

It requires all seven named binaries, copies only untracked/ignored build
artifacts under `vllm/` (never `__pycache__`), refuses to overwrite tracked or
existing E1 files, and writes `e1-artifacts.paths`. It uses shell/Git file
operations with `GIT_OPTIONAL_LOCKS=0`, so B0's index is not even refreshed.
Do not rerun over a partially populated checkout; inspect and resolve any failure
first. Hash comparisons and import checks are reserved for the PBS allocation.
No `.venv` symlink is created.

## Prepared one-A100 PBS validation

`validate-e1-mlp.pbs` uses the confirmed directives:

```text
#PBS -N e1-mlp-validation
#PBS -l select=1:ngpus=1
#PBS -l walltime=01:00:00
#PBS -q normal
#PBS -P personal-siaw0013
#PBS -j oe
```

The normal queue routes these short requests to gdev. No additional model
selector is required; the test verifies that the allocated GPU is an A100.
The script requires `PBS_JOBID` and PBS-provided `CUDA_VISIBLE_DEVICES`. It saves
the assigned identifier before sourcing `activate-build.sh` and `b0.env`, then
restores it. It never substitutes a physical GPU index. Logical device zero
inside PyTorch refers to the sole device exposed by PBS's visibility mask.

All of the following occur only inside the job:

1. Record E1/B0 revisions and status, the manifest and script snapshots.
2. From a neutral working directory (the result directory, so the current
   directory cannot shadow the installation), inspect B0 in a separate process
   with `PYTHONPATH` unset. Verify the installed version and record origins of
   the changed source modules and all seven extensions (`b0-imports.json`).
   A version mismatch stops the job; an import failure or an origin outside the
   B0 checkout is recorded under `import_errors` for review.
3. Run the same interpreter with process-local `PYTHONPATH=$E1_REPO`. Record
   the same origins; every module that imports must come from E1. Import
   outcomes are judged against `b0-imports.json` (errors are compared with the
   checkout root normalized to `<root>`):
   - Source modules and the six required extensions (`_C_stable_libtorch`,
     `_moe_C_stable_libtorch`, `_vllm_fa2_C`, `cumem_allocator`, `spinloop`,
     `fs_io_C`) must import. These are not architecture-specific; FA2 is the
     FlashAttention backend on A100.
   - `_vllm_fa3_C` is optional: FlashAttention 3 targets Hopper, vLLM guards
     its import, and A100 execution does not use it. If it fails in E1 with an
     error identical to B0's, this is recorded under `limitations` and does not
     fail validation. Any other FA3 failure (E1-only or different error) fails.

   Import failures are evaluated at the end, so they never prevent the layer
   check from running and being recorded.
4. Require all seven artifacts in the manifest; compare SHA-256 hashes of every
   copied artifact against B0 and record them in the report.
5. Check that the imported `LlamaMLP` accepts `hybrid_prefill_chunk_size`.
   Initialize real single-rank NCCL/model-parallel state and eager custom ops.
   Run the real `LlamaMLP`, without pytest, checkpoints or downloads.
   `SiluAndMul` dispatches to `torch.ops._C.silu_and_mul`, which
   `_C_stable_libtorch` registers.
6. Save numerical/projection/memory diagnostics in
   `$HOME/fyp/e1-validation/$PBS_JOBID/result.json`. Combined stdout/stderr goes
   to the normal PBS output file in the submission directory. Errors exit
   nonzero; a B0 probe failure stops the job before `result.json` is written.

After explicit job-submission approval, the exact command would be:

```bash
cd "$HOME/fyp/vllm-e1"
qsub research/prefill_pd/scripts/validate-e1-mlp.pbs
```

This command has not been executed. The validation script also refuses direct
execution without `PBS_JOBID`. No packages are installed and B0's files and
editable installation remain unchanged. `PYTHONDONTWRITEBYTECODE=1` avoids writing
bytecode into the shared environment. Worker/runtime caches are not baseline
benchmark results and may be populated by normal imports/execution.

## Standalone numerical contract and fixed tolerances

The test compares the unmodified-path MLP (chunk size zero) against a separately
allocated chunked MLP with identical weights. It checks two shapes:

| Hidden / intermediate size | Chunk size | Token counts |
| --- | --- | --- |
| 64 / 128 | 16 | 1, 15, 16, 17, 32, 49 |
| 4096 / 14336 | 4096 | 1, 4095, 4096, 4097, 8192, 8209 |

The latter uses Llama-3.1-8B MLP dimensions, but seeded synthetic weights, not
checkpoint weights. Gate/up and down weights use standard deviations
`1/sqrt(hidden)` and `1/sqrt(intermediate)` respectively, with unit-normal inputs.
This keeps the test scale controlled as dimensions change. Seed is fixed at zero.

Before execution, acceptance is fixed as follows:

- Both reference projections (gate/up and down) see the entire token count in
  one call.
- Both chunked projections must see the exact expected list of chunk sizes.
  This catches a fallback that returns correct numbers without chunking.
- Shape, dtype, device, contiguity, finite values and input preservation are
  checked. The output's storage must differ from both the input's and the
  reference output's. Output must not retain an autograd graph.
- Inputs and outputs for the unchanged single-call path require exact equality.
- For multiple chunks, every element must satisfy
  `abs(actual-reference) <= 0.001 + 0.01 * abs(reference)`.
- RMS error divided by reference RMS must be at most `2/256 = 0.0078125`.
- Max absolute error and the number of mismatched elements are recorded.

Justification. Chunking changes only the GEMM M dimension; each output row's
reduction is the same mathematical dot product, but cuBLAS may choose a different
tile/split-K algorithm per M, changing FP32 accumulation order. That perturbation
is far below BF16 resolution, so its visible effect is mostly a final rounding
flip of one BF16 ulp. BF16 has 8 significand bits, so one ulp at value `v` is at
most `2^-7 |v| ≈ 0.0078 |v|`; the 1% relative term therefore admits any single
final-rounding flip at any magnitude, but not a two-ulp disagreement just above
a power of two. An intermediate gate/up flip is averaged over the 14336-term down
projection and stays well below one output ulp. With the chosen weight scaling,
outputs have RMS of about 0.6 (confirmed by the CPU smoke run below), so the
`0.001` absolute floor (about 0.17% of output RMS) only matters for outputs near
zero, where relative error is meaningless. The RMS limit equals the largest
relative ulp: it is reached only if essentially every element flips, which
guards against systematic drift. These are prespecified engineering
acceptance thresholds for this controlled test, not a universal forward-error
bound for arbitrary weights or a proof of model-level equivalence. GEMM shape
changes can alter intermediate rounding. The thresholds above (`RTOL=1e-2`,
`ATOL=1e-3`, `NRMSE_LIMIT=2/256`, exact equality for single-call cases) are
fixed in `validate-e1-mlp.py` before any GPU execution. A failure must be
investigated, never silenced by changing them after seeing results. The existing pytest
thresholds remain unchanged.

Each shape is warmed on both paths before recording synchronized incremental
peak allocated bytes. The reference output remains live during the chunked
measurement but is included in its pre-measurement baseline. These measurements
are layer diagnostics, not full-model activation peaks, KV capacity or performance
benchmarks. Allocator history/workspaces can affect them; memory savings are
reported rather than asserted. Input/output/reference buffers are released
between cases. No per-chunk synchronization or cache-clearing shortcut is added.

## Local pre-submission checks (not GPU results)

On the MacBook, with the local B0 venv's CPU PyTorch 2.14 and
`PYTHONPATH` set to this checkout:

- All applicable pre-commit hooks pass on the runbook and three scripts.
  Shellcheck passes on both shell scripts and `bash -n` parses both.
- `deploy-e1-artifacts.sh` was dry-run on two scratch local clones (B0 at
  `5a15108d43`, E1 at `1a58bc5017`) with placeholder `.so` files. It copied
  exactly the seven extensions plus `_version.py`, skipped `__pycache__` and
  untracked non-artifacts, refused a rerun, and refused an unexpected E1
  `vllm/` change.
- `check_shape` from `validate-e1-mlp.py` ran against the real E1 `LlamaMLP`
  on CPU in BF16. A scratch harness replaced `"cuda"` with `"cpu"`, stubbed the
  allocator statistics, used native custom ops and disabled dynamo. All 12
  cases (64/128/16 and 512/1024/128) passed every assertion, with exact expected
  chunk sizes and zero error. The 4096/14336 shape, CUDA kernels, NCCL, memory
  measurement and extension imports were not exercised.
- Unresolved: after all 12 cases passed, the CPU process crashed with exit code
  139 (segmentation fault) inside `cleanup_dist_env_and_memory`, in the native
  `at::accelerator::emptyHostCache` frame. The cause was not investigated. It
  may be specific to macOS CPU PyTorch without an accelerator, but this has not
  been established; it is not assumed harmless. The PBS job calls the same
  cleanup on CUDA, so any crash there must be examined in the PBS log even if
  every case passed. `result.json` is therefore also written just before
  cleanup (status still `failed`); a crash during cleanup leaves that partial
  report with all recorded cases, while a clean exit rewrites it as `passed`.
- `evaluate_imports` was exercised with synthetic probe records: an identical
  B0/E1 FA3 failure is a limitation; E1-only or differing FA3 failures,
  any required-extension failure and any foreign origin are failures.

## Subsequent validation, outside this initial job

The standalone test directly configures the MLP constructor; it does not establish
producer-role propagation, startup memory sizing, residual semantics across full
layers, NIXL transfer correctness or model-output equivalence. The preserved
pytest suite and real PDD validation remain necessary. No success is claimed
until the scheduled test actually runs.

After initial correctness passes, prepare a separately reviewed two-GPU allocation
using `select=1:ngpus=2`, splitting only the identifiers PBS assigns. Preserve the
B0 launcher and its integrity checks. Compare matched eager B0/E1 with producer
budgets 8192 and 65536, decoder budget fixed at 8192, and E1 chunk size 0 or 4096.
Keep output length at 128 pending diagnostic results. Do not assume either large
configuration fits. Retain full KV cache and measure startup KV capacity, actual
runtime memory, maximum input length, TTFT, TPOT, JCT, throughput and failures.

Use `$HOME/.venvs/prefill-workloads/bin/python` for the existing benchmark client
and analysis, only inside allocations. Use the B0 `.venv/bin/python` for vLLM and
MLP validation. No unallocated manual server commands or hardcoded physical GPU
indices from the earlier runbook remain applicable.
