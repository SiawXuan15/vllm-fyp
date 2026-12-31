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

### Job 26443597.pbs101: passed (commit 2c2391b)

Validation status **passed**:

- **Cases:** all 14 cases passed every mandatory numerical correctness gate;
  `failed_cases` is empty.
- **Precision flags:** the BF16 reduction flags were `(True, True)` at the start
  and at the end.

This is the first passing standalone validation. Jobs 26442269 and 26443446
remain recorded as failed at the job level. The result establishes layer-level
correctness of the E1 MLP under synthetic weights only. It does not establish
full-model or PDD correctness; see the full-model section below.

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

## Full-model PDD correctness validation (eager; job 26444094.pbs101 passed)

**Result.** NSCC job `26444094.pbs101` ran this validation in the original
eager-only configuration (both workers `--enforce-eager`, the default
`E1_EXEC_MODE=eager`). The analyzer status was `passed`, with all 41 gates
passing. The setup below is kept unchanged so the result stays reproducible;
the mixed execution mode is a separate, opt-in setting (see "Mixed execution
mode" below) and needs its own validation.

This stage checks Llama-3.1-8B end-to-end through the NIXL connector on two
A100s with E1 off and on. It is a correctness experiment. The memory, KV
capacity, TTFT and TPOT it records are indicative only. The worker probe and the
prompt-logprob requests add overhead, so no performance improvement may be
claimed from it.

**The compiled B0 results are not a matched baseline.** `serve-b0.sh` does not
pass `--enforce-eager`, so the nine preliminary B0 experiments ran with
torch.compile and CUDA graphs. E1 requires eager execution. Every session here,
including E1-off, runs eager with an identical configuration.

### Files

| File | Role |
| --- | --- |
| `scripts/serve-e1.sh` | Separate E1 launcher; `serve-b0.sh` and its source guard are unchanged |
| `scripts/e1_worker_probe.py` | Passive activation recorder, loaded only for correctness runs |
| `workloads/correctness_pdd.py` | Prompt freezing and the session client (standard library only) |
| `analysis/compare_e1_correctness.py` | Prespecified gates; writes `analysis.json` |
| `scripts/validate-e1-pdd.pbs` | Two-GPU job; runs all sessions, then the analyzer |
| `configs/e1-pdd.env.example` | Optional overrides, copied to `$HOME/fyp/e1-pdd.env` |
| `tests/run_pdd_regression.py`, `tests/mock_vllm_server.py`, `tests/run_probe_regression.py`, `tests/run_probe_steps_regression.py` | Local regression tests (see below) |
| `scripts/e1_plan.py`, `configs/e1-pilot-plan.json`, `configs/e1-diagnostic-plan.json` | Frozen pilot and diagnostic run plans; walltime estimate from B0 timestamps |
| `scripts/run-e1-pilot.sh`, `scripts/e1-pilot.pbs` | Pilot and diagnostic runner (B0's per-run procedure) and its two-GPU job |
| `analysis/analyze_e1_pilot.py` | Pilot/diagnostic validation and descriptive paired summary |
| `tests/run_e1_pilot_regression.py` | Runner and analyzer against B0's CPU stub servers |

### Launcher

`serve-e1.sh` has its own guard and does not bypass or modify the B0 one:

- the E1 `vllm/` diff from the pin must be exactly the three E1 files;
- build inputs must match the pin;
- there must be no uncommitted `vllm/` changes;
- the copied artifact manifest must exist.

It runs `$E1_PY -m vllm.entrypoints.cli.main serve` with process-local
`PYTHONPATH="$E1_REPO:$E1_REPO/research/prefill_pd/scripts"`. The B0 editable
installation and the B0 checkout are not modified. The B0 checkout is only read,
for the WL1/WL2 datasets, after their checksums are verified.

Settings shared by every session:

- the model, `--dtype`, `--max-model-len`, `--max-num-batched-tokens 8192`,
  `--max-num-seqs` and `--gpu-memory-utilization`, all from `b0.env`;
- `--enforce-eager`, prefix caching, chunked prefill, FCFS and `--seed 0`;
- the NIXL `kv_load_failure_policy "fail"`.

What differs between E1-off and E1-on is only
`VLLM_HYBRID_PREFILL_CHUNK_SIZE` on the producer: 0 or 4096. The decoder is
always given an explicit 0 and is otherwise identical.

Servers and the proxy bind `127.0.0.1` on ports 8310, 8320 and 8330, with side
channels 5610 and 5611, all distinct from B0's. Each worker gets one of the
PBS-assigned devices.

### Worker probe: no RPC surface

The probe does not use `VLLM_SERVER_DEV_MODE` or `/collective_rpc`. That
endpoint can invoke any worker method by name; dev mode stays disabled, so it is
not exposed at all.

The probe works as follows:

- `E1Probe` is an empty worker extension. It only causes the worker process to
  import the module.
- The import registers global module hooks. These append one JSON line per
  `LlamaForCausalLM` forward pass, recording:
    - the MLP row count;
    - each layer's `hybrid_prefill_chunk_size`;
    - the number of MLP calls that ran `gate_up_proj` more than once;
    - calls over the threshold that did not chunk;
    - the maximum `gate_up_proj` rows;
    - the first layer's `gate_up_proj` split;
    - whether MLP layers ran in order.
- The hooks return nothing, so inputs and outputs are untouched. A CPU test
  confirms the hooked output is bitwise equal to calling `forward` directly.
- `LlamaModel` is skipped deliberately: its `support_torch_compile.__call__`
  bypasses module hooks, whereas `LlamaForCausalLM` keeps the standard
  `nn.Module.__call__`.

Instead of resetting counters, the client records each set's start and end
times. The analyzer attributes forward records to sets by timestamp. This gives
per-set activation for warm-up and every test set, and keeps startup profiling
passes separate. The client waits for each set to finish before the next one,
and leaves a two-second gap between sets.

### Sessions (fresh servers each, fixed order)

| Session | Workers | Producer C | Plan |
| --- | --- | --- | --- |
| `off-a` | P + D + proxy | 0 | `pdd` |
| `on` | P + D + proxy | 4096 | `pdd` |
| `off-b` | P + D + proxy | 0 | `pdd` (repeatability) |
| `ctrl` | P + D + proxy | 0 | `pdd-control` (batch-perturbation control) |
| `direct-off` | P only | 0 | `direct` |
| `direct-on` | P only | 4096 | `direct` |

The `pdd` plan runs these sets in this order:

- `warmup`;
- sequential `S1`, `S2`, `S3`;
- concurrent `S3c`;
- sequential `S4`;
- concurrent `S4c` and `S5`.

`pdd-control` sends the same prompts, but submits every set concurrently. It
measures the numerical variation that vLLM already accepts when batch
composition changes. vLLM is not batch-invariant, which is why
`tests/v1/determinism` exists. E1 changes GEMM row counts in the same way.

The `direct` plan sends non-streaming `prompt_logprobs=5` requests straight to
the producer:

- `D1`, sequential;
- `D1r`, a sequential repeat;
- `D1c`, the same prompts in concurrent pairs, as the control.

The direct sessions are separate prefill-only sessions, so their cache state
cannot reach the PDD comparisons. They use `gpu-memory-utilization 0.70` in both
conditions, for this reason: prompt logprobs allocate a `tokens × vocab` BF16
logits tensor and an FP32 `log_softmax` (`gpu_model_runner._get_prompt_logprobs_dict`).
For an 8192-token forward that is about 6.3 GB, which startup profiling does not
include.

The requests carry no `kv_transfer_params`. The NIXL scheduler then takes its
normal-finish path (`request_finished` returns `False, None`), so nothing is
transferred. `prompt_logprobs` also sets `skip_reading_prefix_cache`, so each
pass recomputes the whole prompt.

### Prompts

The `build` step tokenizes every prompt once, using the producer's `/tokenize`.
All sessions then send token IDs from one manifest, whose SHA-256 must match in
every session.

| Set | Contents | Output tokens |
| --- | --- | --- |
| `S1` | Natural text, 16, 1000, 4095 and 4096 tokens | 128 |
| `S2` | Natural text, 4097, 8192, 8193, 8209, 12305, 16385 and 32773 tokens | 128 for 4097 and 8209, otherwise 32 |
| `S3` | WL1 users 0 and 1, documents 0 to 3 (shared prefixes) | 128 for user 0 document 0, otherwise 32 |
| `S3c` | WL1 users 2 and 3, documents 0 to 3, concurrent | 32 |
| `S4` | WL2 shortest and longest eligible record (user 20 or above) | 128 |
| `S4c` | WL2 three median records, concurrent | 32 |
| `S5` | 64 natural-text prompts of 512 to 2048 tokens, one burst | 32 |
| `D1` | `S1`, `S2` up to 24576 tokens, first `S3`, first `S4` (direct only) | 1 |

Why the prompts are chosen this way:

- **Natural text.** WL1/WL2 prompts are `userN:` followed by repeated `Hi`
  tokens, which gives nearly deterministic next-token distributions and little
  numerical sensitivity. Natural text, from the checked-out `docs/**/*.md`, is
  therefore used for the synthetic sets.
- **No unintended prefix sharing.** Natural-text prompts are disjoint slices of
  one token stream. WL2 users are restricted to indices of 20 or above, because
  WL1 and WL2 user *i* share a long `Hi` prefix.
- **Exercising E1.** At a budget of 8192, a 4097-token forward splits into
  4096 + 1, and 8209 tokens into an 8192 forward (two full chunks) plus 17.

Requests use temperature 0, `ignore_eos`, `logprobs=5`, `return_token_ids` and
`return_tokens_as_token_ids`, and stream through the toy proxy. The proxy sends
the producer `max_tokens=1` with `do_remote_decode`; every generated token comes
from the decoder. Output lengths are 32, with the 128-token subset above. The
official primary benchmark output length remains 16.

### Verified references

- **Pinned `check_logprobs_close`** (`tests/models/utils.py`):
    - prompt logprobs require equal top-k key sets at every position;
    - for generated tokens, at the first mismatch each sequence's token must be in
    the other's top-k, and the loop then stops.
- **Upstream main** (fetched 2026-12-09) has the same rule, with an optional
  `near_tie_tol` (default 0) and a separate `check_logprobs_shift` (a mean/max
  logprob-shift bound).
- Top-5 membership is used as a necessary condition only. On its own it does not
  establish correctness.
- **FlashAttention 2× rule:** verified earlier (see above).
- **NIXL counters** are Prometheus counters, exposed as `<name>_total` and
  created at 0 per engine at startup. `nixl_num_kv_expired_reqs` is counted on
  the producer and the failure counters on the decoder. Both endpoints are
  scraped before and after every set.

### Acceptance criteria (fixed before the GPU run)

The constants are in `compare_e1_correctness.py`:

- `RATIO = 2`;
- `FLOOR_NAT = 1/16`;
- `DIVERGENCE_SLACK = 1`.

They are **provisional engineering acceptance thresholds** for this
experiment. They are not universal BF16 rounding guarantees, and they do not
claim that any larger difference is necessarily wrong. They are fixed now and
must not be tuned after E1 GPU results are seen. If they prove unsuitable,
that is reported as a finding, with the original verdict kept, and any revised
thresholds are prespecified for a new run.

The limit for a metric whose control value is `c` is `2 × max(c, 1/16)`:

- **The 2× factor** is borrowed from the form of FlashAttention's accuracy test:
  E1's error may be at most twice an accepted reference variation.
- **The 1/16-nat floor** equals half the BF16 spacing for logits in [16, 32).
  It is a heuristic lower bound that stops a control that happens to be zero
  from demanding bitwise equality. It is not a bound on vLLM's logprob error.
- **The near-tie rule** relies on the fact that a perturbation of at most *d*
  per logprob can only reorder two tokens whose gap is at most 2*d*.

#### How the controls are obtained

- **Prompt logprobs.** The control is `D1c`, run in the `direct-off` session.
  That session uses:
    - the same prefill-only server type as `direct-on`;
    - the same `--gpu-memory-utilization 0.70`;
    - the same model, dtype, max model length, max batched tokens (8192), max num
    seqs and probe;
    - the same manifest prompts as `D1`.

  The only difference is that `D1c` submits the prompts in concurrent pairs, so
  two requests can share a forward pass. The control variation is the
  per-position difference between `direct-off` `D1c` and `direct-off` `D1`,
  over the same prompts longer than C that the E1 comparison uses.

  Prompt-logprob requests skip prefix-cache reads, so running `D1c` after `D1`
  and `D1r` does not change what it computes.

  The matched-configuration gate enforces that `direct-off` and `direct-on`
  have identical recorded configurations.
- **Generated tokens.** The control is the `ctrl` session: the same PDD
  configuration, with every set submitted concurrently, compared with `off-a`.
- **Was the control actually perturbed?** For each control, the analyzer
  reports whether its batch shapes really differed from the reference
  (`control_perturbation`). If they did not, the control variation is near zero
  and the floor governs. This is reported, not hidden.

Every gate below must pass. The analyzer status is:

- `passed` only if all gates pass;
- `incomplete` if any session, set, request, probe record or the job session
  status is missing or unfinished;
- `failed` otherwise.

#### Completeness gates (status `incomplete` on failure)

- **`complete:job_sessions`:** `sessions.json`, written by the job after every
  session transition, shows all six sessions `completed`. A session left
  `running` (for example after a walltime kill), `failed` or
  `skipped_insufficient_walltime` fails this gate.
- **`complete:prompt_manifest`:** `prompts.json` exists.
- **`complete:sessions_and_sets`:** for every session:
    - `client.json` and `meta.json` load;
    - kind, plan and chunk size match the specification;
    - the set list equals the plan;
    - every set's request IDs equal the manifest's, in order;
    - the manifest digest matches;
    - probe records exist for every expected role.

  When this gate fails, analysis stops, so no comparison runs on partial data.

#### Integrity gates

- **Completion:**
    - every request returns HTTP 200 with no client error;
    - the prompt token IDs are echoed and equal to those sent;
    - `usage.prompt_tokens` equals the prompt length;
    - PDD requests finish with `length` after exactly `max_tokens` tokens, with a
    logprob and a top-5 dict per token;
    - each sampled token appears in its own top-5 dict with the same value;
    - direct requests return one prompt logprob per prompt token;
    - every recorded logprob is finite.
- **Matched configuration:** all PDD sessions share one recorded configuration,
  and both direct sessions share another.
- **NIXL:** in every PDD session and every set, the deltas of
  `nixl_num_failed_transfers`, `nixl_num_failed_notifications`,
  `nixl_num_kv_expired_reqs` and `nixl_num_notifications_after_expiry` are all
  zero. A counter missing from both endpoints fails the gate.

#### Activation gates

- **Producer:** for every producer forward:
    - each layer reports C (4096 or 0);
    - layers run in order;
    - the layer count is consistent;
    - the first layer's `gate_up_proj` rows sum to the forward's rows.

  With E1 on, every layer chunks if and only if rows > C, and no
  `gate_up_proj` call exceeds C.
- **Decoder:** every decoder forward in every session, including startup,
  reports C = 0 and no chunked calls.
- **E1 exercised:** in the E1-on session, sets `S2`, `S3`, `S4` and direct `D1`
  each contain at least one producer forward with rows > C.

#### Exact-equality gates

- **Repeatability:** `off-a` and `off-b` are bitwise identical on all
  sequential sets:
    - tokens, logprobs, top-5 dicts and prompt IDs;
    - producer and decoder per-forward row sequences.

  `D1` must equal `D1r` within each direct session. A failure is investigated,
  not relaxed.
- **Matched conditions:** `on` and `off-a` have identical producer and decoder
  per-forward row sequences in every sequential set.
- **Inactive path:** sequential sets with no producer forward above C in
  either run (`S1` at minimum, which is required) are bitwise identical between
  `on` and `off-a`. Direct prompts of C tokens or fewer have bitwise identical
  prompt logprobs.

#### Numerical gates, generated tokens

These compare `on` with `off-a`, against `ctrl` with `off-a`, over the
sequential sets where E1 activated:

- **Cross top-5:** at every divergence, in sequential and concurrent sets, each
  token is in the other run's top-5 (the upstream rule; necessary, not
  sufficient).
- **Divergence count:** at most 2 × the control's divergences + 1.
- **Logprob shift:** the mean and the maximum absolute sampled-token logprob
  shift over aligned positions before divergence are each within
  `2 × max(control, 1/16)`.
- **Near ties:** the `off-a` gap between the two diverging tokens is within
  `2 × max(control maximum shift, 1/16)`. A token outside the top-5 counts as
  an infinite gap.

#### Numerical gates, prompt logprobs

These compare `direct-on` `D1` with `direct-off` `D1`, against the `D1c`
control above, over prompts longer than C. The metrics use the actual-token
logprob at every position after the first:

- **Shift:** the mean, 99th-percentile and maximum absolute shift are each
  within `2 × max(control, 1/16)`.
- **Top-1 changes:** every top-1 change is a near-tie under the same rule.

Any NaN or infinity makes the affected statistics infinite, so these gates fail
closed.

#### Transfer volume

Equal decoder KV capacity alone is **not** treated as evidence of identical
cache residency or transfer conditions. Transferred bytes and transfer counts
must be equal between `on` and `off-a` for a sequential set only when all of the
following hold for that set:

- the decoder's logged KV capacity is identical in both sessions;
- the decoder per-forward row sequences are identical;
- the decoder's per-set deltas of `prefix_cache_queries`, `prefix_cache_hits`,
  `external_prefix_cache_queries` and `external_prefix_cache_hits` are
  identical and present. The external counters count tokens the decoder loads
  through the connector.
- there are no preemptions on either worker in either session.

For every set, the analyzer records the values and the specific reasons the
conditions were not established. Concurrent sets, where prefix-cache reuse
depends on timing, and any set without this evidence are reported only. The
producer's KV capacity may legitimately differ, because E1 lowers its profiling
peak.

### Report-only

- Divergence positions and every divergence gap in both runs.
- Concurrent-set divergence counts: `on`, `off-b` and `ctrl`, each against
  `off-a`.
- Whether each control actually perturbed batch shapes.
- Prompt-logprob top-1 flip rate, top-5 mismatch rate, and whether the
  upstream strict top-k equality would have held.
- Prompt-logprob statistics by region: unchunked forwards, full chunks and
  remainder rows.
- Peak GPU memory from `nvidia-smi` (500 ms samples).
- The logged `Available KV cache memory` and `GPU KV cache size`.
- Median TTFT and TPOT per set.
- NIXL transfer volumes and the evidence behind any gating.

### Walltime and incomplete runs

**Estimate (not measured):** six fresh server starts. The prefill and decode
workers load in parallel, at about 2–4 minutes per start for an 8B model from
shared storage. Workload per PDD session:

- about 430k prefill tokens, of which the largest prompts are 32k and about 60k;
- about 1,500 sequential eager decode steps.

That is about 5–8 minutes per PDD session. Each direct session, three passes of
about 105k prompt tokens with prompt-logprob serialization, takes about 5
minutes. The total is about 45–70 minutes against the 2-hour limit. This is an
estimate only.

**Safeguards:**

- `E1_JOB_BUDGET_SECONDS` (default 6900) reserves time for teardown and the
  analyzer.
- A session is not started with less than `E1_MIN_SESSION_SECONDS` (default
  900) remaining; it is marked `skipped_insufficient_walltime`.
- Each client run is bounded by the remaining budget, and server start-up by
  `E1_STARTUP_TIMEOUT`.

**What survives a failure:**

- Every session writes into its own directory, and the client rewrites
  `client.json` after each completed set, so completed sessions and sets are
  always kept.
- A failed or timed-out session is stopped and recorded in `sessions.json` and
  `failed-sessions.txt`. The job continues with the next session, prints
  `VALIDATION INCOMPLETE`, and exits nonzero.
- If PBS kills the job, the running session stays `running`. Running the
  analyzer later, inside an allocation, reports `incomplete`.

### Local regression tests (not GPU results)

These are kept in `research/prefill_pd/tests/`, as plain scripts rather than
pytest, and are not part of the upstream `tests/` tree:

```bash
# Client and analyzer against a format-only mock server (needs regex, as in the workload env);
# --exec-mode eager|mixed|both (default both):
python -I research/prefill_pd/tests/run_pdd_regression.py
# Probe with the real E1 LlamaMLP on CPU (needs a vLLM-importable environment):
TORCHDYNAMO_DISABLE=1 PYTHONPATH="$PWD" python research/prefill_pd/tests/run_probe_regression.py
# Probe step recorder (needs torch only):
python research/prefill_pd/tests/run_probe_steps_regression.py
# Pilot/diagnostic runner and analyzer against B0's CPU stub servers:
python research/prefill_pd/tests/run_e1_pilot_regression.py --b0-repo B0_CHECKOUT --workdir NEW_DIR
```

`run_pdd_regression.py` does the following:

- runs the real client against `mock_vllm_server.py` for all six sessions;
- synthesizes probe records inside the recorded set windows;
- requires the clean result to pass, with the control-perturbation report
  present and the transfer-volume gate actually applied;
- requires each of 42 injected faults (eager) or 54 (mixed: 39 of the eager
  faults plus 15 mixed-only ones) to produce exactly the expected failed gates
  and status. The mixed-only faults cover an eager or non-graph decoder, a
  compiled prefill, wrong chunk sizes, unmatched decode steps, active decode
  module hooks, missing step or exec records, the toy proxy, a 5 s keep-alive,
  a decoder log without compilation and a prefill log with graph capture.

The faults include:

- the original 28 cases;
- running, skipped and missing sessions;
- missing status or manifest files;
- missing sets, requests and probe records;
- a changed plan;
- mismatched direct GPU utilization and missing configuration;
- transfer-byte differences with full evidence (must fail);
- transfer-byte differences with differing decoder hits or with preemption
  (must not be gated).

Local development exposed these analyzer and probe defects, all fixed before
any GPU run:

- a crash on a token missing from its top-5 dict;
- order-dependent NaN handling in `max()`;
- a probe split record tied to layer ordinal 0;
- missing probe records being misread as an inactive E1 path.

### Remaining risks

- **Unexercised on GPU:** the hooks have not run inside a real vLLM worker. If
  they never fire, the job is reported `incomplete` because of missing probe
  records.
- **Walltime:** the estimate above is unmeasured.
- **Control strength:** a control that barely changes batch shapes leaves the
  floor in charge. `control_perturbation` makes this visible.
- **Producer KV capacity:** E1-on may have more producer KV capacity than
  E1-off. This is reported, not treated as an error.
- **Repeatability:** E1-off repeatability is a real empirical question. If it
  fails, the cause is investigated before any E1 conclusion.

### NSCC commands (login node: file operations and submission only)

```bash
export E1_REPO="$HOME/fyp/vllm-e1" E1_COMMIT=<new full hash>
git -C "$E1_REPO" status --short          # expect only: ?? e1-artifacts.paths
(
  set -euo pipefail
  git -C "$E1_REPO" fetch origin feat/e1-hybrid-prefilling
  git -C "$E1_REPO" checkout --detach "$E1_COMMIT"
  test "$(git -C "$E1_REPO" rev-parse HEAD)" = "$E1_COMMIT"
  test -s "$HOME/fyp/vllm-fyp/research/prefill_pd/workloads/generated/wl1.json"
  test -s "$HOME/fyp/vllm-fyp/research/prefill_pd/workloads/generated/wl2.json"
)
# Optional overrides: cp "$E1_REPO/research/prefill_pd/configs/e1-pdd.env.example" "$HOME/fyp/e1-pdd.env"
cd "$E1_REPO" && qsub research/prefill_pd/scripts/validate-e1-pdd.pbs   # only after approval
```

Results go to `$HOME/fyp/e1-pdd-validation/<jobid>/`. `sessions.json` gives each
session's state; `analysis.json` gives the overall status (`passed`, `failed`
or `incomplete`), the failed gates, each gate's detail, and the report-only
data.

## Mixed execution mode (eager prefill, compiled decode)

`E1_EXEC_MODE=mixed` is opt-in. With the default, `eager`, the launcher passes
the prefill, decode and proxy processes exactly the arguments and environment
of the configuration validated in job 26444094.pbs101 (checked byte for byte
against the original launcher). The validation job additionally records
`EXEC_MODE=eager` in `config.env`.

| Worker | Eager mode (default) | Mixed mode |
| --- | --- | --- |
| Prefill (producer) | `--enforce-eager` | `--enforce-eager` |
| Decode (consumer) | `--enforce-eager` | vLLM default: torch.compile and CUDA graphs, as in compiled B0 |

Why this needs no core vLLM change:

- E1's eager requirement is its own guard in `vllm/config/vllm.py:2347-2349`.
- The guard returns chunk size 0 for a KV consumer before it checks eager
  execution. The decode worker therefore never chunks, and its compiled graph
  never sees E1's shape-dependent Python branch (`llama.py:122-124`).

### Probe changes

The probe has to stay valid with a compiled decoder:

- Compiled code and CUDA-graph replay bypass module forward hooks, so decode
  module records would be missing or wrong, and Dynamo could try to trace the
  hooks. In mixed mode the decode probe registers no module hooks
  (`E1_PROBE_MODULES=0`).
- With `E1_PROBE_STEPS=1`, both workers record each `Worker.execute_model`
  call as a step record (scheduled tokens and requests). Each worker also
  writes one exec record with `enforce_eager`, the compilation mode, the
  CUDA-graph mode and the resolved E1 chunk size.

Why the step recorder cannot affect compilation or CUDA graphs:

- It wraps the Python method `Worker.execute_model`, which is outside every
  compiled region. vLLM compiles only the model's `forward`
  (`@support_torch_compile`); the worker method dispatches to the model runner,
  which runs the compiled graph or replays a CUDA graph.
- The wrapper calls the original, still decorated with `@torch.inference_mode()`
  and `@with_gpu_sync_check`, and returns its output unchanged.
- It reads two CPU-side fields of `scheduler_output` and writes a line to a
  file. It touches no tensors and issues no CUDA calls, so it cannot cause a
  graph break, a recompilation, a device synchronization or a change to graph
  capture or replay.
- The exec record is written on the first real scheduler step. By then
  `VllmConfig` has been resolved (`enforce_eager` → compilation mode `NONE` and
  CUDA-graph mode `NONE`), and E1's guard has resolved the chunk size. The gate
  therefore checks the configuration the worker actually used, not the
  requested flags.

### Execution evidence from the server logs

The exec record shows what was configured. The logs show what happened. The
analyzers check both:

| Evidence (this vLLM pin, INFO level) | Meaning |
| --- | --- |
| `Dynamo bytecode transform time`, `Compiling a graph for compile range … takes` | torch.compile ran (cold compile cache) |
| `Directly load the compiled graph(s) … from the cache`, `Directly load AOT compilation` | compiled artifacts loaded (warm compile cache) |
| `Graph capturing finished in … secs` | CUDA graphs captured |
| `--cudagraph-metrics` tables (`Runtime Mode` FULL, PIECEWISE or NONE, with counts) | CUDA-graph runtime mode of every scheduled batch: replay versus eager fallback |

- A compiled worker must show compilation or a cache load, and graph capture,
  during startup. The eager prefill worker must show neither.
- `--cudagraph-metrics` is enabled only in untimed runs (mixed correctness
  validation and the diagnostic activation runs). Its tables appear at vLLM's
  stats-logging interval, so they are report-only.
- In timed pilot runs, any compile or capture line between
  `log-offsets-at-benchmark-start.json` and `log-offsets-at-shutdown.json` is
  flagged `compilation_during_benchmark:<role>`. Such a run stays valid but is
  listed in the report for review.

### Analyzer gates in mixed mode

- **`exec_mode` gate per session:**
    - prefill: eager, with chunk 0 or 4096 as configured, and no compile or
    capture lines in its log;
    - decode: compiled, with CUDA graphs and chunk 0, and its log shows
    compilation or a cache load, and graph capture.
- **`research_proxy` gate per PDD session:** the proxy's `PD_PROXY_CONFIG` line
  shows `keepalive_expiry_s` 2.0.
- **Decode batch shapes** come from step records. Module records from a
  compiled decode worker fail the activation gate.
- **Report-only data:**
    - whether prefill step records agree with its module records;
    - compile-cache state (cold or warm);
    - CUDA-graph runtime modes.

The eager gates (41) are unchanged. A clean mixed run has 51 gates: 41, plus
6 `exec_mode` gates, plus 4 `research_proxy` gates.

## Mixed-mode correctness validation (prepared, not run)

This must pass before any timed E1 run. It is the same 26444094 procedure,
prompts and acceptance criteria, with three differences:

- the decode worker runs compiled;
- the proxy is the corrected B0 research proxy, with 2 s keep-alive expiry,
  the same as in the pilot. Its sha256 must match the B0 manifest
  (`research-proxy.txt`; a copy is kept in the result directory);
- both workers run with `--cudagraph-metrics`.

A separate compile cache (`VLLM_CACHE_ROOT=<result dir>/vllm-cache`) leaves the
shared cache untouched.

```bash
cd "$HOME/fyp/vllm-e1"
qsub -l walltime=02:30:00 -v E1_EXEC_MODE=mixed,E1_JOB_BUDGET_SECONDS=8700 \
    research/prefill_pd/scripts/validate-e1-pdd.pbs     # only after approval
```

Passing requires all 51 gates. A decode `exec_mode` failure means the consumer
did not run compiled, so the configuration under test is not the one intended.
That failure is not a numerical correctness result.

## Diagnostic: chunking frequency and memory (separate from timed runs)

Probes and DEBUG logging never run in timed runs. The diagnostic plan
(`configs/e1-diagnostic-plan.json`) runs separately.

**Six memory sessions:** b0, e1-off and e1-on, two each, in balanced order.

- Prefill server only, started with `VLLM_LOGGING_LEVEL=DEBUG`.
- Records vLLM's profiling line (torch peak memory increase, i.e. the
  activation peak during profiling) and "Available KV cache memory", plus GPU
  KV tokens, model-loading memory and the CUDA-graph pool.
- This checks the startup KV capacity directly instead of relying on the
  prediction.
- A missing profiling line invalidates the session. It is never read as zero.

**Four activation runs:** `e1-on-probe` at wl1-x1, wl1-x2, wl1-x4 and wl2-x2.

- The frozen trace, with the probe on the prefill worker only and
  `--cudagraph-metrics` on both workers.
- Inside the benchmark window it reports chunking frequency in two ways:
    - **by forward-pass count:** forwards, chunked forwards, their fraction;
    - **by tokens:** tokens in all forwards, tokens in chunked forwards, their
    fraction.
- It also reports:
    - the distribution of prefill batch sizes, as rows per forward (P50, P95,
    maximum), and row-count bands;
    - chunks per chunked forward;
    - the remainder sizes: E1 splits n rows into ⌈n/4096⌉ chunks, and the last
    holds n − 4096·(⌈n/4096⌉ − 1) rows. They are given as a distribution and
    as bands: 1–512, 513–2048, 2049–4095, and 4096 for exact multiples;
    - forwards in the 4097–4527-row band, where chunking raises the per-layer MLP
    peak instead of lowering it (C·3I/(3I−H) ≈ 4527 for C = 4096);
    - the decoder's CUDA-graph replay fraction under real WL1 and WL2 traffic.

Their timings are not used for performance.

## Pilot (prepared, not run)

The pilot is descriptive. It checks the setup, cost and feasibility, not E1's
effect. Its results go to `$HOME/fyp/results/e1-pilot/<plan id>/`, never inside
the official B0 campaign. The driver refuses an output root inside
`CAMPAIGN_ROOT`, or one whose name doesn't match the plan.

| Arm | Checkout and launcher | Prefill | Decode | E1 chunk |
| --- | --- | --- | --- | --- |
| `b0` | B0 checkout, `serve-b0.sh` (compiled anchor) | compiled | compiled | n/a |
| `e1-off` | E1 checkout, `serve-e1.sh` mixed | eager | compiled | 0 |
| `e1-on` | E1 checkout, `serve-e1.sh` mixed | eager | compiled | 4096 |

Controls, identical to the official B0 campaign:

- the frozen traces and their checksums, read from the B0 checkout;
- absolute QPS values, with no recalibration for E1;
- datasets, output length 16, model snapshot, `max_num_batched_tokens` 8192,
  64 sequences per worker and GPU memory utilization 0.90;
- the corrected research proxy (2 s keep-alive expiry) for every arm;
- B0's benchmark client and per-run procedure, identical for all three arms:
    - fresh prefill, decode and proxy processes;
    - wait for the GPUs to be idle;
    - the same 128-token warm-up request through the proxy;
    - trace checksum verification, then the timed client;
    - metrics and GPU samples;
    - cleanup.
- no correctness probes, no DEBUG logging and no `--cudagraph-metrics`. The
  driver refuses `VLLM_LOGGING_LEVEL` other than unset or INFO, and the
  validator rejects any DEBUG line, probe file or CUDA-graph metrics table in a
  timed run.

Arm-specific execution details:

- **Compile caches:** every arm has its own compile cache,
  `vllm-cache/<arm>` inside the pilot root. Each arm's first run compiles cold
  and its later runs load from the cache, which the report shows per run. No
  arm reuses another arm's or the official campaign's artifacts, and the
  shared cache is never written.
- **Excluded from timing:** compilation and CUDA-graph capture happen during
  server startup, before the warm-up. The timed window starts only after the
  warm-up and the trace check.
- **Startup evidence gate:** both B0 workers and the E1 decoder must show
  compilation and graph capture in their startup logs; the E1 prefill worker
  must show neither.

B0 equivalence and provenance:

- The B0 checkout used by the pilot may be newer than the official campaign
  commit `1201303fc3ec7555662580edae42a56e6cdbb36f`, but only under both of
  these conditions:
    - that commit is an ancestor of the B0 HEAD;
    - none of the benchmark paths differ (`git diff`, checked at run time).
- The benchmark paths are:
    - `vllm`, `csrc`, `cmake`, `requirements`, `CMakeLists.txt`, `setup.py`,
    `pyproject.toml`;
    - the proxy, workloads (client, traces, datasets) and configs;
    - `serve-b0.sh`, `b0-common.sh` and `run-b0-official.sh`;
    - B0's analyzers used for validation.
- Commit 71f316313573667865adf7a5347acc59dd6a9e33 differs from the campaign
  commit only in new analysis scripts, analysis PBS jobs, tests and docs.
- Every job and attempt records three commits: the E1 commit, the B0 HEAD and
  the campaign commit (`attempt.json`, `b0-benchmark-equivalence.txt`).

Analysis (`analysis/analyze_e1_pilot.py`):

- **Paired differences** per condition, given both as absolute values and as a
  percentage of the reference arm:
    - e1-on − e1-off isolates E1 chunking;
    - e1-off − b0 isolates eager prefill and the E1 checkout.
- **Primary metrics:** TTFT and TPOT, each as mean, P95 and P99.
- **Secondary metrics:** JCT and achieved throughput.
- **Execution metrics, also paired:**
    - request completion rate and failed requests;
    - NIXL failures on each worker;
    - dispatch accuracy: arrival error (actual − expected arrival) mean, P99 and
    maximum, dispatch lag P99, and dispatch rate.
- **Diagnostic measurements:** GPU utilization, KV capacity and usage,
  queueing, preemptions, prefix-cache hits and NIXL transfer time.
- **Activation memory** is logged only at DEBUG level. It is therefore measured
  only in the memory sessions; in timed runs it is `n/a` by design.
- With one run per cell, differences are reported without intervals or
  significance claims. Missing values are `n/a`, never zero.

TPOT stays primary. It is not a negative control, because a different prefill
schedule can change decode concurrency and so TPOT. In B0, WL1 2× TPOT tails
varied between repetitions (P95 CV 15.2%, P99 CV 11.0%, cause unconfirmed). So
a single-run pilot TPOT difference at wl1-x2 of that size is within B0's own
run-to-run spread.

### Hypotheses, not findings

These are predictions; the diagnostic and pilot test them:

- **H-KV:** E1 frees about 1.5% more KV capacity at the full-model level. The
  standalone MLP reduction of about 40.5% at 8192 tokens applies to one
  layer's MLP intermediate, not to the whole profiled peak.
- **H-perf:** at these loads, E1's effect on TTFT and TPOT is small. Eager
  prefill (e1-off vs b0) may cost more than chunking (e1-on vs e1-off).
- **H-freq:** chunking activates only on forwards above 4096 rows, so how often
  it activates depends on how WL1 and WL2 batch.

## Resource estimates

B0's measured time per repetition was 1.6–2.0 h for 12 runs (`docs/official-b0.md`
§7.3, about 8–10 min per run). The pilot's estimate assumes E1 arms take 1.25× a
B0 run, because eager prefill and the per-arm compile run are slower, and adds a
1.5× margin, so the pilot job requests the 3 h maximum (4 B0 runs plus
8 E1 runs at 1.25× is about 14 B0-run equivalents). Until NSCC queue limits
are confirmed, no job is planned beyond 3 h. Charging is 64 SU per GPU-hour on
2 GPUs (128 SU per wall-hour).

| Job | Runs | Expected wall | SU expected | SU at walltime |
| --- | --- | --- | --- | --- |
| Mixed-mode correctness | 6 sessions | about 1.3 h | about 170 | 320 (2.5 h) |
| Diagnostic | 6 memory + 4 activation | about 1.1 h | about 140 | 256 (`-l walltime=02:00:00`) |
| Pilot | 12 timed | about 1.9–2.3 h | about 240–300 | 384 (3 h) |
| Full 72-run campaign (estimate only, not prepared) | 72 | 6 jobs, each under 3 h | about 1,200–1,550 | 2,304 |

Before submitting, replace these documented figures with the measured B0 timings.
The command below reads only `started-at`, `finished-at` and `host.txt` files,
and runs in seconds:

```bash
cd "$HOME/fyp/vllm-e1/research/prefill_pd"
$HOME/.venvs/prefill-workloads/bin/python scripts/e1_plan.py estimate \
    --manifest "$HOME/fyp/vllm-fyp/research/prefill_pd/configs/official-conditions.json" \
    --plan configs/e1-pilot-plan.json \
    --b0-campaign "$HOME/fyp/results/b0-official-seed0-v2"
```

If the estimate exceeds the job's walltime, resubmit the same plan: the
driver skips runs that already have a valid attempt.

## Runbook order

1. Mixed-mode correctness (above). Stop if it fails.
2. Diagnostic: `qsub -l walltime=02:00:00 -v E1_PLAN=diagnostic,EXPECTED_E1_COMMIT=<e1>,EXPECTED_B0_COMMIT=<b0> scripts/e1-pilot.pbs`
3. Pilot: `qsub -v E1_PLAN=pilot,EXPECTED_E1_COMMIT=<e1>,EXPECTED_B0_COMMIT=<b0> scripts/e1-pilot.pbs`
4. Review the KV capacity, chunking frequency and paired pilot differences.
   Then decide whether to prepare the full paired campaign.

`EXPECTED_B0_COMMIT` is the B0 checkout's current commit. It provides the
frozen inputs, the client and `serve-b0.sh`; the pilot verifies the traces
against their recorded checksums. Both checkouts must be clean.
`B0_CAMPAIGN_COMMIT` defaults to `1201303fc3ec7555662580edae42a56e6cdbb36f`
in `e1-pilot.pbs`. The runner refuses a B0 checkout whose benchmark paths
differ from it.

A larger token budget is out of scope here. Compiled E1 has its own section
below and its own runbook; the mixed-mode correctness job is held.

## Deferred: larger prefill token budget

**Not prepared.** This changes the frozen 8192-token budget and is deferred
until the mixed-mode pilot has been reviewed. The original plan was: these matched eager
configurations with the probe disabled (leave `E1_PROBE_DIR` unset):

| Configuration | Producer budget | E1 chunking |
| --- | --- | --- |
| B0 | 8192 | disabled |
| B0-large | 65536 | disabled |
| E1-small | 8192 | enabled |
| E1-large | 65536 | enabled |

Keep the decoder configuration identical across all four, retain full KV for
NIXL, and do not assume B0-large fails or E1-large fits. Measure:

- activation memory and startup KV capacity;
- supported context length;
- TTFT, TPOT and JCT;
- throughput and failures.

The official primary output length is 16.

Use `$HOME/.venvs/prefill-workloads/bin/python` for clients and analysis, and
the B0 `.venv/bin/python` for vLLM, only inside allocations. Do not hardcode
physical GPU indices.

## Compiled E1: opaque custom op (prepared, not run)

**Status:** implemented and tested locally only. No GPU result exists for it. The
eager prototype and the mixed-mode infrastructure above are unchanged and stay
as the fallback; the mixed-mode correctness job is held.

### Design

`VLLM_HYBRID_PREFILL_IMPL=op` (default `eager`) selects the compiled prototype.
On a producer-only worker every `LlamaMLP` then calls the custom op
`vllm::llama_hybrid_prefill_mlp(x, layer_name)`, registered with
`direct_register_custom_op` and a fake implementation returning
`empty_like(x)`. torch.compile and Inductor see one opaque node per layer with
no shape-dependent branch; the Python body runs at the real row count:

- `hybrid_prefill_forward` splits n rows into ceil(n / C) contiguous chunks
  whose sizes differ by at most one (largest ceil(n / ceil(n / C)) <= C), writes
  each chunk's `_forward` output into one preallocated output, and calls
  `_forward` directly when n <= C. For example, 4097 rows give 2049 + 2048
  (the eager prototype gives 4096 + 1), and 8193 rows give 3 x 2731.
- `_forward` is the unchanged MLP, so the op uses the module's own layers.
  With compiled vLLM defaults (custom ops disabled), `SiluAndMul` inside an
  opaque op runs vLLM's own `torch.compile`d native implementation
  (`CustomOp.maybe_compile`, dynamic shapes), not unfused eager ops.
- C is 0 (op inserted, no chunking: the E1-op control) or 1..4096
  (`HYBRID_PREFILL_MAX_OP_CHUNK_SIZE`). The eager prototype keeps its fixed
  chunks and its guard unchanged.
- The op is on the prefill worker only. Consumers resolve `none`.
- Both env vars are in `envs.environment_variables`, so `compile_factors()`
  hashes them: each implementation and chunk size gets its own compile cache
  key. Jobs still use a separate `VLLM_CACHE_ROOT` per arm; vLLM points
  Inductor's cache inside it, which also holds the inner `SiluAndMul` compile.

The guard (`VllmConfig.get_hybrid_prefill_mode`) rejects the op unless the model is
native unquantized BF16 `LlamaForCausalLM` with silu MLPs and `mlp_bias=False`,
TP = PP = DP = 1, no prefill or decode context parallelism, no weight
offloading, and no model-class overrides, pooling, LoRA or speculative
decoding. It also rejects C outside 0..4096 and unknown implementations. The
eager prototype's checks and error message are unchanged; `mlp_bias` stays
allowed there because the eager loop chunks the whole module.

### Arms (compiled B0 stays the production reference)

| Arm | Prefill worker | Decode worker | Isolates |
| --- | --- | --- | --- |
| b0 | compiled B0 checkout | compiled | production reference (unchanged) |
| E1-off | compiled, no op (same model graph as B0) | compiled | checkout equivalence |
| E1-op | compiled, op with C = 0 | compiled | cost of the op boundary |
| E1-on | compiled, op with balanced C = 4096 | compiled | chunking (E1-on vs E1-op) |

`serve-e1.sh` launches them with `E1_EXEC_MODE=compiled` and
`E1_PREFILL_IMPL=eager|op`; eager and mixed launches are byte-identical to
before. The pilot driver, plan and analyzer are not yet extended to these arms:
that waits for the compiled correctness result.

### CUDA-graph capture limit: 128, not 512

The default capture limit is `min(max_num_seqs x decode_query_len x 2, 512)`
(`vllm/config/vllm.py`, `_set_cudagraph_sizes`). With B0's `max_num_seqs=64`
and no speculative decoding this is 128, so the default sizes are
1, 2, 4, 8, 16, ..., 128 (19 sizes). The op never chunks inside a CUDA graph (128 < C), and
prefill steps above 128 tokens run the compiled graph without CUDA graphs, as in
B0. The compiled analyzer gates the resolved limit (exec record) at 128.
Confirm from B0's startup logs (read-only, on the login node):

```bash
R=$HOME/fyp/results/b0-official-seed0-v2
grep -ohE "max_cudagraph_capture_size['\"]?: ?[0-9]+" \
    "$R"/runs/*/attempt-*/prefill.log "$R"/runs/*/attempt-*/decode.log | sort | uniq -c
f=$(ls "$R"/runs/*/attempt-*/decode.log | head -1)
grep -m1 -ohE "cudagraph_capture_sizes['\"]?: ?\[[0-9, ]*\]" "$f"
tr '\r' '\n' < "$f" | grep "Capturing CUDA graphs" | grep -oE "[0-9]+/[0-9]+" | sort -u
```

Expect only the value 128 (one or more matches per log), the 19 sizes above,
and `19/19` progress lines.

### Probe and analyzer

- Compiled workers record scheduler steps only (no module hooks).
- `E1_PROBE_OP=1`, set only on an op prefill worker, wraps the op's Python body.
  One `op_forward` record per model forward gives the rows, layers and observed
  chunk sizes. Compiled graphs call the body as an opaque op, so Dynamo never
  traces the wrappers. CUDA-graph replays skip it.
- `compare_e1_compiled.py` imports `compare_e1_correctness.py` unchanged and
  feeds it step-based batch shapes. It requires:
    - every prefill step above 128 tokens to have exactly one op forward at the
    step's token count, all layers, with ceil(n / C) balanced chunks;
    - E1-off to have no op records;
    - both workers compiled with CUDA graphs, the intended mode and limit 128;
    - the research proxy's 2 s keep-alive.
- Its numerical comparisons:
    - total E1 (`on` vs `off-a`) and op boundary (`op` vs `off-a`), with the
    frozen control-relative thresholds;
    - chunking only (`on` vs `op`): inactive sets and prompts must be bitwise
    equal. Inactive bitwise equality against E1-off is report-only, because
    the op moves the MLP out of the Inductor graph.

### Validation jobs (prepared)

| Job | GPUs | Contents |
| --- | --- | --- |
| `validate-e1-op.pbs` | 1 | Standalone: shapes 64/128/16 and 4096/14336/4096. Eager bitwise equalities; observed balanced chunks; float64 accuracy with the frozen thresholds; Inductor-compiled structure and outputs; CUDA-graph capture and replay at 1, 8 and 128; memory against the balanced and fixed-chunk predictions. |
| `validate-e1-compiled.pbs` | 2 | Full model: sessions off-a, op, on, off-b, ctrl, direct-off, direct-op, direct-on. Fresh servers, research proxy, per-arm compile caches. |
| `e1-memory-budget.pbs` | 1 | Exploratory memory-only study of the eager prototype (below). |

### Exploratory memory-only study (eager prototype)

E1-off and E1-on prefill workers start with identical eager settings at token
budgets 8192, 16384, 32768 and 65536. The job:

- uses one GPU, fresh processes, alternating arm order and DEBUG logging;
- stops each worker once healthy, serving no requests;
- runs a pre-run check against the model's `config.json`, weight size,
  `MAX_MODEL_LEN`, `max_num_seqs` and GPU memory, and skips budgets that
  cannot fit;
- records the outcome (healthy, OOM or timeout), vLLM's profiled activation
  peak, non-KV memory, available KV memory, KV token capacity and the
  nvidia-smi peak. Unlogged values are reported as unavailable.

For Llama-3.1-8B on a 40 GB A100 at 0.90 utilization, the check admits all
four budgets: 15 GiB of weights, an unchunked MLP peak of 5.25 GiB at 65536
tokens, and 8 GiB of KV for one 65536-token request, against 36 GiB.

This is one startup per cell. It shows whether chunking changes memory at
larger budgets; it does not predict compiled performance, and the official
8192-token configuration is unchanged.

The study runs the eager prototype, whose chunks are fixed at 4096 rows, while
compiled E1-on uses balanced chunks. vLLM's memory profile is one forward of
exactly the budget's row count, and every budget here is a multiple of 4096,
so fixed and balanced chunking split the profiled forward identically (for
example, 16384 rows into four chunks of 4096). The profiled peaks therefore
carry over to balanced chunking as far as chunk sizes go. They still do not
carry over to compiled execution, where Inductor plans buffers differently and
the op boundary changes what is live around the MLP. Compiled activation
savings are measured independently by `validate-e1-op.pbs`, which compares
compiled op-without-chunking against compiled op-with-chunking peaks and gates
that chunking lowers the peak whenever n > C.

### Standalone validator: recompile-limit failure and isolation

The first `validate-e1-op.pbs` run (NSCC job 26633348) stopped with
`FailOnRecompileLimitHit` (limit 8) before any actual-shape result. Cause,
reproduced on CPU by `run_op_regression.py`:

- `torch.compile(module)` compiles `LlamaMLP.forward`, one code object shared
  by every instance. Dynamo guards each cache entry on the instance's
  attributes (the layer name, the op flag), so each module needs its own
  entries, and all of them count against one limit of 8.
- The small shape compiled 2 entries for each of ref, op0 and opc (a size-1
  specialization and a dynamic graph). The actual shape's ref and op0 took the
  7th and 8th, and opc failed on its guard
  `self.hybrid_prefill_layer_name == 'h4096c.op0'`. All nine actual-shape
  cases then failed before any memory, recompile or CUDA-graph phase.

Fix, without raising the limit or dropping `fullgraph=True`:

- each shape runs in a fresh process (`--shape-index`, internal), with 6
  entries per process; the parent merges the reports and records each
  process's exit code, PID and recompile limit, gated at the default 8;
- a case that raises is an execution failure (`case_completed`), its later
  phases are marked untested, and if any case failed the shape's structure,
  recompile, multilayer and CUDA-graph phases are untested rather than run on
  partial state; a crashed shape process is `shape_process_completed`;
- `coverage` in `result.json` lists completed, failed and untested cases and
  phases, so an untested gate is never read as a pass.

Real model: this does not carry over to serving. vLLM compiles
`LlamaModel.forward` once with `fullgraph=True` and drops Dynamo guards
(`vllm/compilation/wrapper.py:125-145`), and every decoder layer's MLP is
inlined into that one frame, where layer names are constants. The inner
`SiluAndMul` compile (`custom_op.py:259-264`) is a staticmethod
(`activation.py:140-141`) shared by all 32 layers without `self` guards, and
each layer's Inductor backend wrapper compares equal to the others
(`torch/__init__.py:2854`), so they do not force backend-mismatch recompiles.
The new multilayer phase checks this: 32 op layers with distinct names, compiled
once, must take fewer graphs than layers and none after warm-up (on CPU: 2
graphs, 32 op nodes each, 0 later). The inner `SiluAndMul` compile runs only
on the GPU (Inductor), so that part of the check is GPU-only.

### Standalone memory gates: caching-allocator model (job 26642143)

Job 26642143 completed all 17 cases, and every numerical, structure,
recompile, multilayer, CUDA-graph and execution gate passed. Five original
memory gates failed, all comparing a measured peak with the theoretical
formula (`predicted_peaks` in `validate-e1-mlp.py`, unchanged):

| n | original gate | measured | formula | difference |
| --- | --- | --- | --- | --- |
| 4095 | `eager_opc_matches_balanced_prediction` | 352,321,536 | 352,235,520 | 86,016 |
| 4095 | `eager_opc_not_above_fixed_chunk_prediction` | 352,321,536 | 352,235,520 | 86,016 |
| 4608 | `eager_opc_matches_balanced_prediction` | 236,978,176 | 235,929,600 | 1,048,576 |
| 8193 | `eager_opc_matches_balanced_prediction` | 302,706,688 | 302,026,752 | 679,936 |
| 8209 | `eager_opc_matches_balanced_prediction` | 303,009,792 | 302,673,920 | 335,872 |

The fifth failure, the fixed-chunk gate at 4095, is inferred: at n <= C the
fixed-chunk prediction equals the balanced one. Confirm it from `result.json`.

Cause: the formula models only the allocator's 512-byte rounding. PyTorch's
caching allocator also rounds a new segment above 10 MiB up to 2 MiB, and
splits a large block only when more than 1 MiB is left over. Otherwise it
hands out the whole block, and `max_memory_allocated` counts all of it. The
measurement empties the cache before each call, so every tensor gets a fresh
segment, and later chunks reuse those segments, extra bytes included. The
difference is therefore 0 whenever every tensor is a multiple of 2 MiB (for
example n = 4096 or 8192), and otherwise at most 1 MiB per large tensor live
at the peak. Eager and compiled chunked peaks are equal at every size because
both run the same op body.

Rules verified against PyTorch 2.14.0. The wheel's `torch.version.git_version`
is `08187d9e0fba026dc8217405802ab5381dc88d90`; at that commit and at tag
v2.14.0 (`2b3ec348`), `c10/cuda/CUDACachingAllocator.cpp`,
`c10/core/AllocatorConfig.h` and `.cpp` are identical. The installed header
differs only by a packaging guard. The NSCC runs report `2.14.0+cu126`; the
CUDA variant does not change these files.

| Rule | Source (2.14.0) |
| --- | --- |
| 512-byte rounding | `CUDACachingAllocator.cpp:3060-3072` |
| segment size: <= 1 MiB: 2 MiB; < 10 MiB: 20 MiB; else 2 MiB multiple | `:3695-3703`, `AllocatorConfig.h:16-25, 339` |
| split: small pool >= 512 left; large pool > 1 MiB left | `:3675-3693` |
| best fit | `:3714` |
| allocated bytes count the block after the split decision | `:2162` |
| defaults: no expandable segments, unlimited max split size | `AllocatorConfig.h:341, 352` |

`scripts/e1_alloc_model.py` replays the reference and op-body allocation
sequence under these rules. It reproduces all nine measured eager chunked
peaks exactly, the five that passed and the four that failed, and an
independent closed-form oracle agrees for every n from 366 to 12,299.

Gates from now on (`validate-e1-op.py`); the theoretical formula is still
computed and reported (`predicted_balanced`, `predicted_fixed_chunk`,
`theoretical_slack`) but no longer gates:

- `memory:allocator_config_default`: no `PYTORCH_ALLOC_CONF`,
  `PYTORCH_CUDA_ALLOC_CONF` or `PYTORCH_HIP_ALLOC_CONF`, and the native
  backend; the model applies only then;
- `memory:eager_reference_matches_allocator_model` and
  `memory:eager_opc_matches_allocator_model`: exact equality, with the free
  cached blocks recorded before each call (`torch.cuda.memory_snapshot`)
  seeded into the model;
- `memory:eager_opc_slack_within_split_bound`: 0 <= measured - formula <=
  1 MiB per large live tensor, from the split rule alone;
- `memory:eager_opc_not_above_fixed_chunk_allocator_model`, and the unchanged
  `memory:compiled_opc_below_compiled_op0`.

The theoretical-to-allocator change comes from the allocator's source, not
from the observed differences; there is no tolerance. Compiled peaks depend
on Inductor's buffer planning and are not modelled.

Reanalysis of job 26642143, read-only and CPU-only, without a GPU run:
`analysis/reanalyze_op_memory.py` copies the original memory gates verbatim
and adds `retro:*` gates on the recorded measured values. Its outputs are
`reanalysis.json`, `memory_cases.csv`, `memory_savings.csv` and `report.md`.
Measured savings, which are ratios of measured peaks, are reported apart from
theoretical savings, which are predictions. It refuses to write inside the
result's directory and checks that the input is unchanged.

The reanalysis does not turn job 26642143 into a passed run. That job
failed: its five failed memory gates stand, and its exit status 1 is derived
from `all_failures` in `result.json`. `report.md` states that first, then the
separate retrospective result. `reanalysis.json` keeps them apart as
`original_job` and `summary.retrospective_status`, and lists verified
allocator behaviour (`verified`) separately from assumptions about the
original NSCC environment (`assumptions`). The script runs under
`python -I` and imports neither torch nor vLLM.

Allocator settings: evidence and assumptions.

- Verified: vLLM does not set any allocator variable; it only reads them
  (`vllm/device_allocator/alloc_conf.py`). The research scripts set none.
- Verified by the measurements: expandable segments would remove every
  difference (the split threshold becomes 512 bytes), so the four measured
  differences exclude it. The reanalysis reports this per case.
- Not recorded by job 26642143, so assumed: the environment from
  `activate-build.sh` and `b0.env` set no allocator variable; no reusable free
  cached block existed at each call; `roundup_power2_divisions`,
  `max_split_size_mb` and garbage collection were off (not modelled). Future
  runs record the settings and the free blocks, and gate the settings.

### Gate categories and frozen thresholds

`validate-e1-op.py` writes `failures_by_category`, keeping memory gates
(`memory:*`) apart from numerical correctness gates (bitwise equalities, input
preservation and accuracy), from structure, recompile, multilayer and
CUDA-graph gates, and from execution failures (a phase or process that did
not complete).
A memory gate failing says nothing about numerical correctness, and the
reverse. The accuracy thresholds are imported from `validate-e1-mlp.py`, frozen
before any compiled GPU run and recorded in the report; they are not to be
relaxed after GPU results are seen. Measured peaks are always written, whether
their gates pass or fail.

### Differences from the released PrefillOnly artifact

From `eval/end_to_end/server.sh` in the artifact (lines in the investigation
notes) and our frozen manifest (`configs/official-conditions.json`) and
`b0.env`:

| Setting | PrefillOnly (`prefill_csjf`) | Our B0 and E1 (primary) |
| --- | --- | --- |
| Serving architecture | two prefill-only replicas, session routing | PDD: one prefill and one decode worker, NIXL |
| `max_num_seqs` | 1 (set) | 64 |
| `max_num_batched_tokens` | `MAX_MODEL_LEN` (set): 17251 WL1, 60103 WL2 | 8192 |
| `max_model_len` | 17251 / 60103 (set) | 65536 |
| Chunked prefill | forced on by V1 (inferred), but never splits a prompt because the budget equals the context length | on (set); prompts above 8192 tokens are split |
| Hybrid chunk | 4096 (`PREFILL_ONLY_CHUNK_SIZE`, set), applied during graph splitting | 4096, balanced, as an opaque op (compiled E1) |
| Compilation | `-O 3` | compiled defaults, CUDA-graph capture limit 128 |
| Scheduling | CSJF with fairness 500 | FCFS |
| Baselines | all `--enforce-eager` | compiled B0 |

So the artifact's hybrid prefilling replaces scheduler chunking (one whole
prompt per forward, chunked only inside the MLP), while in our configuration
the scheduler already caps a forward at 8192 tokens and E1 chunks within that.
The 8192-token budget stays the primary configuration; the larger-budget
memory study is supplementary and exploratory.

### Local checks (not GPU results)

- `tests/run_op_regression.py` (CPU): balanced bounds for many n and C; the op
  bitwise equal to the reference (C = 0) and to the per-chunk concatenation;
  one full-graph compile with the op as a single opaque node; guard accept and
  reject cases; probe op records.
- `tests/run_compiled_regression.py`: the compiled analyzer passes a clean
  synthesized result and fails each injected fault with exactly the expected
  gates.
- `tests/run_alloc_model_regression.py`: each allocator rule at its
  boundaries; the nine measured sizes; n = 1..12,299 against an independent
  oracle and invariants (difference >= 0 and within the split bound, none at
  2 MiB-aligned sizes, none with expandable segments); the reanalysis
  (refusals, unchanged input, missing data inconclusive, an extra 512 bytes
  fails); the validator's new memory gates.
- `tests/run_memory_budget_regression.py`: the memory summary, OOM
  classification, unavailable values and fail-closed missing runs.
- `validate-e1-op.py --smoke`: two small shapes on CPU with `aot_eager`, each
  in its own process.
- `tests/run_launch_matrix_regression.py`: runs `validate-e1-pdd.pbs` (eager
  and mixed, 14 launches each) and `validate-e1-compiled.pbs` (18 launches)
  through the real `serve-e1.sh`, with stub GPU tools, servers and clients.
  It checks each launch's execution mode, hybrid-prefill implementation and
  chunk size per role, probe settings, compile caches and proxy. It also
  checks that invalid prefill settings are refused, and that decode and
  proxy ignore inherited `VLLM_HYBRID_PREFILL_*` and `E1_PREFILL_CHUNK_SIZE`.
  `--serve-e1 PATH` runs another launcher; with the one at `09742bd9` the
  compiled job loses `on/decode` and `on/proxy` ("Compiled mode chunks only
  with E1_PREFILL_IMPL=op"), because the jobs pass the session's chunk size
  to every role. On bash < 4.4 (macOS) the jobs end with a known
  empty-array error after their last session; the test tolerates exactly
  that and checks everything else.
- `tests/run_compiled_diagnosis_regression.py` and
  `tests/run_chunk_breakdown_regression.py`: the two read-only diagnostics
  below, on synthetic results with injected faults; both check that the
  result directories are byte-identical afterwards.

### Diagnosing a failed compiled correctness job (read-only)

Both tools read existing results only, write to an output directory that
must lie outside every result directory, never re-gate and never change a
threshold. Their reports separate observations from hypotheses.

- `analysis/diagnose_e1_compiled.py --result R --output-dir OUT
  [--eager-analysis A] [--compare-caches]`: failed gates, exec records, KV
  capacity, recompile placement against startup, inactive-request
  differences per session pair, direct prompt-logprob differences, flips with
  the reference gap classified, a BF16 logit-grid check and, optionally, the
  per-arm compile caches. Differing cache entries are observations; they do
  not show that a kernel caused an output difference.
- `analysis/chunk_breakdown.py --result R --output-dir OUT [--eager-result E]
  [--limit L]`: for every direct D1 prompt above the chunk size, every
  compared position by scheduler step, chunk index and size, absolute row,
  row within the chunk and relative position, with every nonzero delta and
  top-1 flip listed. For an unavailable flip gap (E1's top-1 absent from the
  reference's recorded top-5 plus prompt token), the gap is at least the
  reference's top-1 minus its 5th-ranked logprob: a lower bound above the
  limit is a confirmed violation, otherwise the case is inconclusive. The
  limit is the analyzer's `prompt_logprobs:top1_flips_are_near_ties` limit
  unless `--limit` is given. With `--eager-result` it also places the eager
  job's deltas by its fixed chunks. That comparison changes execution mode
  and chunking policy together, so it cannot attribute a difference to the
  policy alone. Prompt logprobs exist only for rows that predict a prompt
  token, so a prompt's last row (for example the 1-row fixed remainder of a
  4097-token prompt) has no compared position.

For job 26646690, GEMM kernel selection by row count is a hypothesis for why
only later chunks differ; neither tool tests it, and neither small deltas nor
identical later outputs exclude an implementation error or earlier KV
differences.

### Remaining risks

- Inductor's handling of the op, its CUDA-graph behaviour and its memory are
  untested on a GPU until `validate-e1-op.pbs` runs.
- The inner `SiluAndMul` compile is separate from vLLM's model compile, at
  first use (startup). It is compiled with `dynamic=True`, so balanced chunk
  sizes should share one graph after the 0/1 specialization seen at the
  size-1 CUDA-graph capture; Dynamo still evaluates its guards on each call.
  Detection: `validate-e1-op.py` gates that new row counts after warm-up add
  no Dynamo graphs; `validate-e1-compiled.pbs` sets `TORCH_LOGS=recompiles`
  on every worker and the analyzer reports the per-worker count (report-only,
  since startup may recompile legitimately). A recompile during a timed run
  would not appear in vLLM's compile log lines, so the future compiled pilot
  must keep `TORCH_LOGS=recompiles` and fail a run with any recompile after
  its benchmark-start log offset.
- The op boundary removes MLP fusion opportunities inside the model graph;
  E1-op measures that cost.

### Revised resource estimates (64 SU per GPU-hour)

| Job | GPUs | Expected wall | SU expected | SU at walltime |
| --- | --- | --- | --- | --- |
| Standalone op validation | 1 | 0.3–0.5 h | 20–30 | 64 (1 h) |
| Compiled full-model correctness | 2 | 1.9–2.2 h | 245–280 | 384 (3 h) |
| Memory-only study | 1 | 0.5–0.7 h | 30–45 | 96 (1.5 h) |
| Mixed-mode correctness (held) | 2 | about 1.3 h | about 170 | 320 |
| Compiled pilot (not prepared): b0 + 3 compiled arms x 4 conditions | 2 | about 2.5–3 h | 320–384 | 384 per job |

The compiled correctness estimate scales the mixed estimate (6 sessions, about
1.3 h) to 8 sessions and adds prefill compilation: cold for the first session
of each arm, cache loads after. The memory study runs eight sequential startups
in one single-GPU allocation, about 3–4 minutes each including model load and
teardown. Running both arms at once on two GPUs would halve the wall time at the
same SU, but would compare different physical GPUs, so it stays on one.

### Runbook order (compiled)

1. `qsub scripts/validate-e1-op.pbs`. Stop if any gate fails.
2. `qsub scripts/validate-e1-compiled.pbs`. Stop if it fails.
3. Independently, at any time: `qsub scripts/e1-memory-budget.pbs`.
4. Then extend the pilot to the compiled arms, for review before any timed run.
