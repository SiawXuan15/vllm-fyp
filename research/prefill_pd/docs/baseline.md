# B0: Reproducible Baseline

## 1. Objective

B0 establishes the performance baseline for the existing vLLM Prefill-Decode Disaggregation (PDD) architecture before introducing PrefillOnly-inspired optimizations.

The experimental configurations are:

| Configuration | Hybrid Prefilling | JCT-aware Scheduling |
| --- | --- | --- |
| B0 | Disabled | Disabled |
| E1 | Enabled | Disabled |
| E2 | Disabled | Enabled |
| E3 | Enabled | Enabled |

Only the prefill worker will be optimized. The decode worker and NIXL connector remain unchanged.

CPU KV-cache offloading and suffix KV-cache discarding are outside the implementation scope. Full KV-cache information required by the decode worker must be preserved.

## 2. Baseline Revision

Pinned vLLM commit:

`b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0`

Research-only commits on top of this revision are permitted.

Baseline verification must ensure that serving-related source files remain unchanged relative to the pinned revision.

## 3. Experimental Environment

| Parameter | Configuration |
| --- | --- | --- |
| Development host | Apple Silicon MacBook Air |
| Execution platform | NSCC ASPIRE 2A |
| GPU | NVIDIA A100-SXM4-40GB |
| GPU count | 2 |
| Prefill worker | 1 GPU |
| Decode worker | 1 GPU |
| GPU placement | Same compute node |
| Tensor parallelism | 1 per worker |
| Model | meta-llama/Llama-3.1-8B |
| Precision | BF16 |
| KV-cache connector | NixlConnector |
| Installation | Native vLLM source build |

The model and tokenizer revisions must be recorded and frozen before performance comparisons.

## 4. Baseline Server Configuration

| Parameter | Initial Value |
| --- | --- | --- |
| Maximum model length | 65536 |
| Maximum batched tokens | 8192 |
| Prefill maximum sequences | 64 |
| Decode maximum sequences | 64 |
| GPU memory utilization | 0.90 |
| Prefix caching | Enabled |
| Existing chunked prefill | Enabled |
| Scheduling policy | FCFS |
| Server random seed | 0 |

These values are initial configurations and remain subject to GPU memory and runtime validation.

Any configuration changes required for an optimization must be documented. Additional control experiments should be performed when configuration differences may affect performance independently of the optimization.

## 5. Existing vLLM Functionality

The inspected baseline already supports:

- Scheduler-level chunked prefill.
- Prefix caching and reusable KV-cache blocks.
- FCFS and priority scheduling.
- CPU KV-cache offloading mechanisms.
- NIXL-based KV-cache transfer.

Existing scheduler-level chunked prefill is not equivalent to PrefillOnly's layer-wise hybrid prefilling.

Hybrid prefilling targets non-attention operations within a forward pass, rather than simply dividing input tokens into separate scheduler iterations.

JCT-aware scheduling will investigate cache-aware completion-time estimation and scheduling recalibration.

The existing KV-cache ownership and transfer-completion contracts must be preserved.

## 6. Primary Experimental Workloads

The primary workloads are adapted from the PrefillOnly experimental artifact.

| Parameter | WL1 | WL2 |
| --- | ---: | ---: |
| Users | 20 | 60 |
| Requests per user | 50 | 1 |
| Total requests | 1000 | 60 |
| Mean user-history length | 14000 | 40000 |
| User-history standard deviation | 3000 | 10000 |
| Minimum user-history length | 11000 | 10000 |
| Maximum user-history length | 17000 | 60000 |
| Mean document length | 150 | 2 |
| Dataset seed | 0 | 0 |
| Primary output length | 16 | 16 |

The WL2 generation parameters follow the released artifact.

WL1 provides repeated user prefixes and opportunities for prefix-cache reuse.

WL2 provides long-context requests with limited intentional prefix sharing.

The original one-token output configuration is adapted to a 16-token primary output length. That keeps the benchmark focused on the prefill path while still allowing TPOT estimation. 128-token generation is retained for secondary output-length sensitivity experiments. See `docs/saturation.md` §3 for the diagnostic evidence.

The built-in vLLM synthetic benchmark remains available for supplementary testing but is not the primary experimental workload.

See `workloads/README.md` for generation and reproducibility details.

## 7. Workload Arrival Model

Requests follow a user-level Poisson arrival process.

- Inter-user arrival intervals follow an exponential distribution.
- Requests belonging to the same user are submitted at 0.1-second intervals.
- Arrival schedules are generated offline.
- Requests are submitted asynchronously according to their scheduled timestamps.
- Identical datasets and arrival schedules are reused across compared configurations.

Arrival scheduling is adapted from the PrefillOnly workload methodology rather than claimed to reproduce its exact original random sequence.

## 8. Dataset Reproducibility

WL1 and WL2 are generated using fixed parameters and random seeds.

The generated datasets are validated using the Llama-3.1-8B tokenizer.

SHA-256 checksums are recorded in:

`workloads/dataset_checksums.sha256`

Generated datasets are excluded from Git and regenerated on the execution platform.

Checksum verification must pass before benchmarking.

## 9. Benchmark Infrastructure

The primary benchmark client is:

`workloads/benchmark_pdd.py`

The client submits asynchronous streaming HTTP requests through the PDD proxy.

It records:

- Expected and actual request arrival timestamps.
- Time to First Token (TTFT).
- Time per Output Token (TPOT).
- Job Completion Time (JCT).
- Input and output token counts.
- Request success or failure.
- Total benchmark duration.

The client validates stream completion, generated text, token usage information and expected output length.

Incomplete or invalid responses must not be treated as successful requests.

Results are analyzed using:

`analysis/analyze_results.py`

## 10. Performance Metrics

The primary performance metric is TTFT.

Secondary metrics include:

- TPOT.
- JCT.
- Request throughput.
- Output-token throughput.
- Prefix-cache hit rates.
- GPU memory utilization.
- GPU utilization.
- KV-cache transfer statistics.

Report mean, P50, P95 and P99 latency where applicable.

TPOT is estimated from the elapsed time between the first and last observed generated text chunks, divided by the number of output tokens minus one.

Client-side streaming measurements may be affected by buffering and multiple tokens appearing within a single response chunk.

Client TTFT includes routing, queueing, prefill computation, KV-cache transfer and decoder processing.

GPU memory samples are device-wide measurements and must not be interpreted as exact peak tensor allocations.

Separate profiling runs are required for detailed GPU computation and transient memory measurements.

## 11. Offered Request Rate Calibration

The reference request rate is calibrated separately for WL1 and WL2 using B0 on the target hardware. It is the mean saturated throughput (successful requests / total duration including drain) under all-at-once submission, over three independent repetitions (rep1–rep3) that all use seed 0 and identical request order, with workers restarted per repetition. See `docs/saturation.md`.

The original paper's hardware-specific request rates must not be assumed to apply directly to NSCC.

The proposed experimental load factors are:

- 0.25 × reference QPS.
- 0.5 × reference QPS.
- 1 × reference QPS.
- 2 × reference QPS.
- 3 × reference QPS.
- 4 × reference QPS.

The earlier latency-threshold calibration (`docs/calibration.md`) is retained as diagnostic evidence only.

Once calibrated, the same workload-specific reference rates must be used across B0, E1, E2 and E3.

Overloaded conditions must be reported separately from sustainable operating conditions.

## 12. Experimental Procedure

1. Verify the baseline revision and source integrity.
2. Activate the NSCC execution environment.
3. Verify the model and tokenizer revisions.
4. Generate and validate WL1 and WL2.
5. Verify dataset checksums.
6. Start the prefill worker, decode worker and PDD proxy.
7. Verify server health and actual NIXL transfers.
8. Validate standalone and PDD generation correctness.
9. Validate long-context and concurrent request feasibility.
10. Confirm streaming response and token usage compatibility.
11. Calibrate B0 request rates.
12. Execute repeated performance experiments.
13. Preserve raw results, logs and experimental metadata.

Restart workers and proxy between independent experimental runs to prevent unintended cache carryover.

Any warmup procedure must be explicitly documented and consistently applied across configurations.

## 13. Correctness Requirements

Before accepting performance results:

- Confirm successful model loading on both GPUs.
- Verify deterministic generation against standalone vLLM where appropriate.
- Confirm actual NIXL KV-cache transfers.
- Verify input and output token lengths.
- Test repeated prefixes and concurrent requests.
- Confirm that incomplete responses are rejected.
- Record transfer failures and runtime errors.
- Validate long-context requests without unexpected truncation.

Successful HTTP responses alone are insufficient to establish PDD correctness.

## 14. Experiment Reproducibility

Each experiment should preserve:

- Git revision and working-tree status.
- Model and tokenizer revisions.
- Python dependency versions.
- GPU and CUDA environment.
- Server configuration.
- Dataset checksums.
- Arrival schedule and random seed.
- Prefill, decode and proxy logs.
- Raw benchmark results.
- GPU and worker metrics.
- Experiment commands.

Do not overwrite final experimental result directories.

Report failed requests separately. Do not present latency measurements from successful requests alone as evidence that an overloaded configuration is sustainable.

## 15. Current Validation Status

Completed:

- NSCC native vLLM installation.
- Basic CUDA execution.
- Two-GPU PDD smoke test using Qwen3-0.6B.
- NIXL transfer verification for the smoke test.
- WL1 and WL2 generation.
- Dataset token-length validation.
- Dataset checksum verification.
- Asynchronous request replay.
- Mock HTTP streaming tests.
- Incomplete response detection tests.
- Baseline source verification.

Pending:

- Final mock regression test confirmation.
- Llama-3.1-8B PDD deployment.
- Standalone versus PDD correctness validation.
- GPU memory and concurrency validation.
- Actual PDD benchmark-client compatibility.
- B0 saturation throughput calibration (`scripts/saturate-b0.pbs`).
- B0 performance experiments.
- Hybrid Prefilling implementation.
- JCT-aware Scheduling implementation.
- Combined optimization evaluation.

Local mock-server results are functional validation results and must not be reported as actual vLLM performance measurements.

## 16. References

- PrefillOnly paper: <https://arxiv.org/abs/2505.07203>
- PrefillOnly artifact: <https://zenodo.org/records/16972909>
- vLLM Prefill-Decode Disaggregation RFC: <https://github.com/vllm-project/vllm/issues/19038>
