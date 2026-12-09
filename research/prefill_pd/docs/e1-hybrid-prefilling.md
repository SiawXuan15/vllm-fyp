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
   Check that the manifest exists and that E1's build inputs still match the
   pin (only the three E1 Python files may differ).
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
6. Run the validation phases described under "Revised GPU validation" and
   save them in `$HOME/fyp/e1-validation/$PBS_JOBID/result.json`. Combined
   stdout/stderr goes to the normal PBS output file in the submission directory.
   Errors exit nonzero; a B0 probe failure stops the job before `result.json`
   is written.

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

## Validation history

### Job 26442269.pbs101: failed (first GPU run)

Exit status 1 after 2m18s on an NVIDIA A100-SXM4-40GB, torch 2.14.0+cu126.

- The B0 import probe passed for all seven compiled extensions, with no import or
  origin errors. E1 executed the real `LlamaMLP`. An optional `nixl_ep` import
  warning was printed and was not the cause of the failure.
- All six 64/128/16 cases passed. The 4096/14336 cases with 1, 4095 and 4096
  tokens were bitwise identical to the unchunked path.
- The 4097-token case failed the original elementwise criterion (`assert_close`,
  `rtol=1e-2`, `atol=1e-3`, at line 204 of the validator then in use):
    - Projection sizes were correct: reference `[4097]`, chunked `[4096, 1]`.
    - 598 of 16,781,312 elements failed and 2,673 differed.
    - Max absolute difference 0.009765625 at index (4096, 1068). Greatest
    relative difference 69.0, at index (4096, 665).
    - Whole-tensor NRMSE was 7.30e-5, against a reference RMS of 0.597.
- The 8192 and 8209 cases never ran.
- Measured incremental peaks:

  | Shape | Tokens | Reference (bytes) | Chunked (bytes) |
  | --- | --- | --- | --- |
  | 64/128 | 17 | 13,312 | 14,848 |
  | 64/128 | 32 | 24,576 | 16,384 |
  | 64/128 | 49 | 37,888 | 18,944 |
  | 4096/14336 | 4097 | 352,407,552 | 385,884,160 |

This failure stands as recorded; it is not reinterpreted as a pass. The original
elementwise statistics are still computed and reported (report-only) on every rerun.

### Job 26443446.pbs101: failed at job level (revised validator, commit 2c69387)

The job exited with status 1. Its validation status is **failed**, because the
validator counted every diagnostic error as a case failure. Recorded results:

- **Mandatory gates:** all 14 cases (64/128/16 and 4096/14336/4096, seven token
  counts each) passed every mandatory numerical correctness gate.
- **Precision flags:** the BF16 reduction flags were `(True, True)` at the start
  and at the end.
- **Only recorded failures:** the eight `fp32_reduction_split_k_disallowed`
  diagnostic runs, one per case with more than C tokens. Each raised:

  ```text
  RuntimeError: torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction(..., allow_splitk=False) requires the cuBLASLt backend
  ```

  The message names the FP16 flag although the BF16 flag was set; this is
  PyTorch's wording. So `(False, False)` cannot run on the default cuBLAS
  backend.
- **Measured incremental peaks**, 4096/14336, C = 4096 (all equal to the
  predictions):

  | Tokens | Reference (bytes) | E1 (bytes) |
  | --- | --- | --- |
  | 4097 | 352,407,552 | 385,884,160 |
  | 8192 | 704,643,072 | 419,430,400 |
  | 8193 | 704,729,088 | 419,438,592 |
  | 8209 | 706,105,344 | 419,569,664 |

  The 8192, 8193 and 8209 values were predicted before this job, so this is
  their first confirmation. At 8192 tokens the layer's incremental peak falls
  by 40.5%. At 4097 tokens E1 uses 9.5% more, because one full chunk plus the
  preallocated output exceeds the unchunked peak just above C.
- **Stage diagnostics at 4097 tokens**, remainder row, production default
  `(True, True)` vs `fp32_reduction_split_k_allowed` `(False, True)`:

  | Comparison | Production | FP32 reduction |
  | --- | --- | --- |
  | Gate/up, chunked vs full: nonidentical elements | 10,136 | 67 |
  | Gate/up, chunked vs full: max ulp | 29,883 | 16 |
  | Down projection on identical inputs: nonidentical elements | 24 | 24 |
  | Final MLP: nonidentical elements | 2,784 | 668 |
  | Final MLP: max ulp | 30,179 | 104 |

  All full-chunk rows were identical under both settings.

**Interpretation.** Removing reduced-precision reduction shrinks the remainder
row's discrepancy by more than an order of magnitude. This strongly supports
reduced-precision (BF16) reduction as the main source of the variation. It does
**not** independently establish the split-K mechanism:

- the split-K-disabled setting could not run;
- under `(False, True)` the remainder still differs (67 gate/up elements and
  24 down-projection elements on identical inputs), so 1-row and N-row GEMMs
  differ even with FP32 reduction.

Two notes on reading the max-ulp figures:

- The metric is the ordered-integer distance between BF16 bit patterns. For
  values of opposite sign, that distance is the sum of their two magnitudes in
  ulps, so a figure near 30,000 indicates a value near zero that changed sign,
  not a large numerical error. It is report-only.
- The mandatory gates use RMS-based regional criteria, the same-size bitwise
  control, and exact equality at or below the chunk size.

### Correction to the original tolerance derivation

The earlier justification said that a flipped gate/up intermediate value "stays
well below one output ulp". That was wrong. Each output sums 14336 weighted
BF16-rounded intermediates, so the error is *additive*: it scales with the
output RMS, not with each element's own value. For outputs near zero the
relative difference is unbounded (69.0 observed), and `atol=1e-3` is below the
error the BF16 pipeline itself produces. In a CPU simulation, even the
FP32-accumulating path differs from an unrounded float64 MLP by up to about
0.006 at outputs with |ref| < 0.01. The elementwise criterion could therefore
fail on behaviour that is not an E1 defect, and it no longer gates.

### Working hypothesis (split-K mechanism not confirmed)

The remainder chunk is a 1-row GEMM. cuBLAS may choose a split-K kernel for it,
and PyTorch's default `allow_bf16_reduced_precision_reduction=True` permits
split-K partial sums to be reduced in BF16. vLLM itself disables this setting
where FP32 split-K sums matter (`vllm/models/flint/ops/linear.py`) and in
batch-invariant mode (`vllm/model_executor/determinism/batch_invariant.py`).

A CPU simulation (`R = 32` rows, seeded weights as in the validator) is
consistent with this:

- **FP32 split-K, only the summation order changed:** about 1% of outputs differ
  and none fail the original criterion.
- **Split-K with BF16-rounded partial sums:** 67–70% of outputs differ, 17–19%
  fail, and the per-row NRMSE is 0.005–0.0056.
- **Observed remainder row (GPU):** about 65% differ, 14.6% fail, and the per-row
  NRMSE is about 0.0047 (derived as 7.30e-5 × √4097).

This simulation is not evidence about the A100. Job 26443446 later measured,
on the A100, that removing reduced-precision reduction reduces the remainder
discrepancy from 10,136 to 67 gate/up elements and from 2,784 to 668 final
outputs. That strongly supports reduced-precision reduction as the main cause.
The exact split-K mechanism remains unconfirmed, because `(False, False)` is
unsupported on the default cuBLAS backend.

## Revised GPU validation

### Cases and inputs

| Hidden / intermediate | Chunk C | Token counts |
| --- | --- | --- |
| 64 / 128 | 16 | 1, 15, 16, 17, 32, 33, 49 |
| 4096 / 14336 | 4096 | 1, 4095, 4096, 4097, 8192, 8193, 8209 |

The added `2C+1` case isolates a one-token remainder after two full chunks.
Weights are seeded synthetic values (standard deviations `1/sqrt(hidden)` and
`1/sqrt(intermediate)`), not checkpoint weights. Inputs are unit-normal, from a
generator seeded by the token count. Each shape runs three independent phases per
case: memory, then correctness, then stage diagnostics.

### Gating thresholds (fixed before the GPU rerun)

The validator reports each gate under `gates` and lists failed gates under
`failures`. "Region" means the rows in complete chunks (`full_chunks`) or the
rows in the final partial chunk (`remainder`), evaluated separately.

| Gate | Rule | Justification |
| --- | --- | --- |
| Projection sizes | Reference: one call of N rows; chunked: exactly the chunk list | Detects a fallback that is numerically right but never chunks |
| Layout, storage, input | Shape, dtype, device, contiguity, no autograd graph; output storage distinct from input and reference output; input unchanged bitwise | E1's output contract |
| Finite values | Reference, chunked and float64 outputs all finite | NaN/Inf would make every comparison meaningless |
| Tokens ≤ C | Chunked output bitwise equal to the reference | Both paths run identical kernels on identical inputs; never relaxed |
| Reference repeatability | Two runs of the unmodified MLP on all N rows, and on each chunk alone, are bitwise equal | Precondition for the same-size control; a failure fails validation and makes that control not evaluable, rather than relaxing it |
| Same-size control | Each chunk of E1's output bitwise equals the unmodified MLP run on that chunk alone | E1 = unmodified vLLM applied per chunk; exact, no tolerance |
| Region NRMSE vs unchunked | `rms(chunked − unchunked) / rms(unchunked) ≤ 2/256` | The original prespecified limit, now applied per region so the remainder is not diluted by full-chunk rows |
| Region error ratio vs float64 | `rms(chunked − R64) ≤ 2 · max(rms(unchunked − R64), 2^-12 · rms(R64))` | See below |

`R64` is the MLP computed in float64 from the same BF16 inputs and weights,
with no intermediate rounding.

**Error-ratio justification.** FlashAttention's tests (`tests/test_flash_attn.py`,
Dao-AILab/flash-attention `main`, checked 2026-12-09) assert, under the comment
"Check that FlashAttention's numerical error is at most twice the numerical
error of a Pytorch implementation":

```python
assert (out - out_ref).abs().max().item() <= 2 * (out_pt - out_ref).abs().max().item()
```

There, `out_ref` is an upcast FP32 reference and `out_pt` is a low-precision
PyTorch baseline (`upcast=False, reorder_ops=True`). The same verbatim pattern
appears for `attn` and `dqkv`. In our adaptation, `R64` plays `out_ref` and the
unmodified vLLM MLP plays `out_pt`. Unlike FlashAttention, the gate uses RMS
error rather than maximum absolute error. The maximum of thousands of
near-zero-dominated errors is an extreme-value statistic: the CPU simulation
reached a 1.88× max-abs ratio while the RMS ratio stayed at 1.30–1.45×. So the
max-abs ratio is reported, not gated. Other FlashAttention variants (factors 3
and 5, additive constants) were seen only in a tool-generated summary, were not
verified, and are not cited.

**Denominator handling.** Rounding every output once to BF16 already gives a
relative RMS error of about ulp/√12 ≈ 1.6e-3 (≈ 2^-9.3). So `rms(unchunked − R64)`
should stay well above the floor `2^-12 · rms(R64)`, which is about 6.5× smaller.
The CPU simulation's unchunked error was 3.5e-3, about 14× the floor. If the
unchunked error is at or below the floor, the floor is used and
`error_ratio_denominator_floored` is recorded. If `R64` and the
unchunked output are both exactly zero, the gate passes only if the chunked
error is also exactly zero. The same exact-zero rule applies to the NRMSE gate
when the unchunked RMS is zero. Non-finite metrics fail.

vLLM's own BF16 practice supports moving away from tight elementwise checks:
`tests/kernels/allclose_default.py` uses BF16 `rtol=1.6e-2, atol=1e-3`, and
`tests/kernels/quantization/test_rdna3_w4a16.py` gates BF16 on relative L2
error (`_REL_L2_TOL = 1e-2`). The `2/256` NRMSE limit is stricter than that.

These thresholds are fixed in `validate-e1-mlp.py` before the rerun. A failure
must be investigated, never silenced by changing them after seeing results.
The existing pytest thresholds are unchanged.

### Report-only diagnostics

- **Original criterion:** the `assert_close(rtol=1e-2, atol=1e-3)` statistics,
  whole-tensor and per region: failing and nonidentical counts, maximum absolute
  and relative differences, and their indices.
- **Per-region error detail:** max ulp distance between chunked and unchunked,
  maximum absolute error of each path against `R64` and their ratio, and a
  near-zero bucket (|R64| < 0.02 · RMS) with each path's maximum absolute error.
- **Stage diagnostics** for every case with more than C tokens, under each
  reduction setting below:
    - gate/up: one call on all rows vs per-chunk calls, and each vs float64 rounded
    to BF16 (nonidentical count and max ulp per region);
    - activation: elementwise invariance (bitwise check that per-chunk calls equal
    one call), and activation of chunked vs full gate/up;
    - down projection on *identical* inputs: per-chunk vs all rows, and each vs
    float64 rounded to BF16;
    - full MLP chunked vs unchunked;
    - the cuBLAS kernel names (via `torch.profiler`) for gate/up on all rows, on
    one full chunk and on the remainder.
- A diagnostic that cannot complete is recorded as a failure, because the
  evidence it was meant to provide is then missing. The single exception is the
  exactly matched unsupported `(False, False)` condition described under
  "Isolating the reduction mechanism".

### Isolating the reduction mechanism

PyTorch 2.14 accepts `(allow_reduced_precision, allow_splitk)`. The PyTorch
notes (2.15 docs, "Reduced Precision Reduction in BF16 GEMMs") state the BF16
default is `True`, that `(False, False)` disables both reduced-precision and
split-K reductions, and that `(True, False)` is not supported "because reduced
precision reductions require split-k". The local torch 2.14 build agrees: it
rejects `(True, False)` and accepts the other states.

The diagnostic runs three settings:

| Setting | Flags | Purpose |
| --- | --- | --- |
| `production_default` | unchanged, `(True, True)` | Reproduces B0 serving |
| `fp32_reduction_split_k_allowed` | `(False, True)` | Removes BF16 reductions, keeps split-K |
| `fp32_reduction_split_k_disallowed` | `(False, False)` | Removes split-K |

The first two settings isolate reduced-precision reduction, and the last two
were intended to isolate split-K itself. A reduced-precision reduction without
split-K cannot be tested, because PyTorch does not support it.

**`(False, False)` is unsupported on the default backend.** Job 26443446 showed
that it raises the `RuntimeError` quoted above on the cuBLAS backend. The
validator now classifies a diagnostic error as an *unsupported optional
diagnostic* only if all of the following hold:

- the setting is `(False, False)`;
- the exception's type is exactly `RuntimeError` (not a subclass such as an
  out-of-memory or CUDA error);
- the first line of its message equals that exact text.

Such a run is recorded as `status: "unsupported_optional"`, with the reason,
under `unsupported_optional_diagnostics` per case and in the report. It is
neither a failure nor evidence. Every other diagnostic exception remains a
recorded failure, and CUDA errors remain fatal.

Isolating split-K would need a diagnostic-only run on the cuBLASLt backend
(`torch.backends.cuda.preferred_blas_library("cublaslt")`). That changes the
GEMM library itself and is not implemented.

**Limitation.** The default BLAS backend is cuBLAS, not cuBLASLt. The locally
available torch 2.14 headers show how these flags map to cuBLASLt reduction-scheme
masks, but not how the cuBLAS path applies `allow_splitk`. The PyTorch notes do
not distinguish the two libraries. The recorded kernel names are therefore the
evidence. If the kernels for a setting are unchanged, that setting's effect on
the cuBLAS path is unconfirmed, and the combined result does not isolate the
exact mechanism.

The settings are diagnostic only. They are changed inside a context manager
that always restores them and fails fatally if it cannot. The report records the
flags at the start and end, and validation fails unless they match. Production
settings, and the correctness and memory phases, always use the unchanged B0
defaults (`VLLM_BATCH_INVARIANT=0`). The E1 MLP implementation is unchanged.
It will change only if the diagnostic shows an actual implementation defect.

### Failure collection

- Each phase of each case runs separately. A recoverable exception (including an
  out-of-memory error) is recorded with its traceback under `errors`, the phase
  is marked failed, and the run continues.
- A CUDA error (`torch.AcceleratorError`, or a message naming a CUDA/cuBLAS
  failure, illegal memory access, device-side assert or launch failure) is
  fatal. It stops all GPU work, the CUDA context is not used again, and
  distributed cleanup is skipped.
- `result.json` is saved after every case, before cleanup, and at exit. The
  overall status is `passed` only if there are no import failures and no case
  failures and the precision flags were restored. Otherwise the job exits 1.

### Memory: theoretical predictions (separate from measurements)

One MLP call's incremental peak (input excluded) is the activation (N·I) plus
the larger of gate/up (N·2I) and the down output (N·H), in BF16 with
allocations rounded up to 512 bytes. The chunked path adds its preallocated
output (N·H) and peaks at one full chunk. Predictions are stored as
`memory_predicted_bytes`; measurements, which never gate, as
`memory_measured_bytes`.

| Shape | Tokens | Predicted reference | Predicted chunked |
| --- | --- | --- | --- |
| 64/128 | 17 | 13,312 | 14,848 |
| 64/128 | 32 | 24,576 | 16,384 |
| 64/128 | 49 | 37,888 | 18,944 |
| 4096/14336 | 4097 | 352,407,552 | 385,884,160 |
| 4096/14336 | 8192 | 704,643,072 | 419,430,400 |
| 4096/14336 | 8193 | 704,729,088 | 419,438,592 |
| 4096/14336 | 8209 | 706,105,344 | 419,569,664 |

The formula was derived after job 26442269 and reproduces its four measured
values exactly, so those four are not an independent confirmation. The 8192,
8193 and 8209 predictions are untested. Chunking reduces this layer's peak only
when N > C · 3I / (3I − H) ≈ 4527 tokens at C = 4096. These are layer-level
figures, not full-model activation peaks, KV capacity or performance results.

### Running a new validator commit on NSCC

The existing E1 clone, its copied artifacts and `e1-artifacts.paths` are reused.
Do not rerun `deploy-e1-artifacts.sh` (it refuses an existing manifest) and do
not recopy the extensions. Checkout keeps the untracked/ignored artifacts in
place. Inside the allocation, `validate-e1-mlp.pbs` re-checks that the manifest
exists, that E1's non-Python build inputs equal the pin, and that E1's `vllm/`
differs from it only in the three E1 files. It then re-hashes every artifact
against B0 as before.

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
- The first validator's `check_shape` ran against the real E1 `LlamaMLP` on
  CPU in BF16 (12 cases, 64/128/16 and 512/1024/128) and passed. The GPU later
  failed at 4097 tokens (job 26442269), so this CPU pass says nothing about
  shape-dependent cuBLAS behaviour.
- The revised validator's `run_shape` ran on CPU against the real E1 `LlamaMLP`.
  The scratch harness set the device to CPU, stubbed allocator statistics, used
  native custom ops and disabled dynamo.
    - All 14 cases (64/128/16 and 512/1024/128, seven token counts each) passed
    every gate, with error ratio 1.0 and all three diagnostic settings recorded.
    - The BF16 reduction flags were restored to `(True, True)`.
    - Kernel names were "profiler unavailable" on CPU, as expected.
- Injected faults:
    - **Corrupted chunked rows:** failed the same-size control, the regional NRMSE
    and the error-ratio gates, attributed to the correct region.
    - **Recoverable exception in one phase:** recorded, and later cases still ran.
    - **`torch.AcceleratorError`:** stopped the run at that case.
    - **All-zero reference and outputs:** passed only with zero chunked error.
    Adding 1e-3 to the chunked output failed every regional gate.
- After job 26443446, unsupported-diagnostic handling was tested on CPU by
  injecting errors into the real diagnostic loop:
    - **Classified unsupported optional:** the exact message under
    `(False, False)`, including when a C++ trace line follows it. Nothing was
    counted as a failure.
    - **Still failures:** the same message under `(False, True)`, a different
    `RuntimeError` message, the message with extra text on its first line, an
    out-of-memory error carrying the message, and a `ValueError` carrying it.
    - **Fatal stop:** a `torch.AcceleratorError` carrying the message.
    - The flags ended at `(True, True)` in every case.
- Not exercised locally: CUDA kernels, cuBLAS reduction settings, the profiler,
  NCCL, memory measurement and the 4096/14336 shape.
- Unresolved: after all 12 cases passed, the CPU process crashed with exit code
  139 (segmentation fault) inside `cleanup_dist_env_and_memory`, in the native
  `at::accelerator::emptyHostCache` frame. The cause was not investigated. It
  may be specific to macOS CPU PyTorch without an accelerator, but this has not
  been established; it is not assumed harmless. The PBS job calls the same
  cleanup on CUDA, so any crash there must be examined in the PBS log even if
  every case passed. `result.json` is therefore also written just before
  cleanup (status still `failed`); a crash during cleanup leaves that partial
  report with all recorded cases, while a clean exit rewrites it as `passed`.
  The revised validator's CPU harness calls `run_shape` directly and never
  calls this cleanup, so the crash was not re-tested; it remains unresolved.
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
