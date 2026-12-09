# B0 QPS Calibration

> **Status (2026-12-09):** This document records the exploratory,
> latency-based calibration with 128 output tokens. Its results are retained
> unchanged as diagnostic evidence. The primary B0 configuration now uses
> **16 output tokens**. Reference QPS is now the mean saturated throughput,
> measured with all-at-once submission over three seed-0 repetitions; see
> [saturation.md](saturation.md). The acceptance criteria in §10 are not used
> for reference QPS selection.

## 1. Objective

The objective of calibration is to determine suitable reference request
arrival rates for the unmodified vLLM prefill-decode disaggregation
(PDD) baseline, referred to as B0.

Calibration is performed separately for WL1 and WL2 because their
input lengths, prefix-sharing characteristics, and computational
requirements differ.

The calibrated arrival rates will be used consistently across:

- B0: Original vLLM PDD.
- E1: PDD with Hybrid Prefilling.
- E2: PDD with JCT-aware Scheduling.
- E3: PDD with both optimizations.

The primary objective is to improve time to first token (TTFT)
without degrading time per output token (TPOT).

## 2. Experimental Environment

| Parameter | Setting |
| --- | --- |
| Platform | NSCC ASPIRE 2A |
| GPU | 2 x NVIDIA A100-SXM4-40GB |
| Model | meta-llama/Llama-3.1-8B |
| Precision | BF16 |
| Prefill workers | 1 |
| Decode workers | 1 |
| KV connector | NixlConnector |
| Maximum model length | 65536 |
| Maximum batched tokens | 8192 |
| Maximum sequences | 64 |
| GPU memory utilization | 0.90 |
| Prefix caching | Enabled |
| Chunked prefill | Enabled |
| Scheduling policy | FCFS |
| Output length | 128 tokens (exploratory; primary is now 16) |
| Server seed | 0 |
| Logging level | INFO |

The model weights and tokenizer are loaded from an immutable local
Hugging Face snapshot.

The original vLLM engine source code is preserved during baseline
calibration.

## 3. Workload Characteristics

The workloads are adapted from the PrefillOnly artifact.

| Parameter | WL1 | WL2 |
| --- | --- | --- |
| Users | 20 | 60 |
| Requests | 1000 | 60 |
| Requests per user | 50 | 1 |
| Minimum input tokens | 11157 | 16797 |
| Maximum input tokens | 17159 | 60009 |
| Mean input tokens | 14613.55 | 41057.63 |
| Output tokens | 128 | 128 |

WL1 evaluates workloads with shared user-history prefixes and
multiple requests per user.

WL2 evaluates long-context workloads without meaningful
user-level prefix sharing.

All dataset checksums and token lengths were verified using
the pinned model tokenizer.

## 4. Request Arrival Model

Requests are grouped by user.

User arrival intervals follow an exponential distribution.
The user arrival rate is derived from the target request arrival
rate and the average number of requests per user.

For WL1, requests belonging to the same user are submitted at
fixed 0.1-second intervals.

For WL2, each user submits one request.

The initial calibration uses arrival seed 0.

The benchmark uses open-loop asynchronous request submission.
Request arrivals do not wait for earlier requests to complete.

## 5. Initial Calibration Rates

The initial exploratory arrival rates are:

| Condition | WL1 QPS | WL2 QPS |
| --- | --- | --- |
| 1 | 1 | 0.1 |
| 2 | 2 | 0.2 |
| 3 | 4 | 0.4 |
| 4 | 8 | 0.8 |
| 5 | 16 | 1.6 |

The complete workload dataset is used for each condition.

These rates are exploratory and are not final reference rates.
Additional conditions may be evaluated if necessary to identify
the sustainable operating region.

## 6. Experimental Isolation

Each calibration condition starts fresh prefill and decode
worker processes and a fresh PDD proxy.

The workers are restarted between conditions to prevent
unintended prefix-cache reuse across experiments.

The prefix-cache reset API was investigated. However, successful
API responses do not independently establish that all
connector-managed state has been reset.

Worker restarts are therefore used for initial calibration.

Prefix reuse within an individual workload run remains enabled.

All worker restarts occur within the same PBS GPU allocation.

## 7. Warm-Up Procedure

Each condition performs one standardized warm-up request before
collecting benchmark measurements.

The warm-up uses an unrelated short prompt and generates
128 output tokens.

Warm-up results are excluded from the measured workload.

Prometheus metrics are captured after warm-up and before
the benchmark begins.

The initial warm-up procedure must be reviewed during pilot
testing to determine whether additional warm-up is required
for representative execution shapes.

## 8. Performance Metrics

The following metrics are collected:

- Time to first token (TTFT).
- Time per output token (TPOT).
- Job completion time (JCT).
- Mean, P50, P95, and P99 latency.
- Request success and failure rates.
- Realized request arrival rate.
- Achieved request throughput.
- Input and output token throughput.
- Request drain time.
- Peak outstanding successful requests.
- GPU utilization and memory usage.
- Prefill-side prefix-cache statistics.
- NIXL transfer statistics.
- KV-cache preemption and server queueing statistics.

TTFT is measured at the client from request submission to the
first observed nonempty generated-text event.

TPOT is calculated using the elapsed time between the first
and last observed generated-text events divided by the number
of output tokens minus one.

Streaming events do not necessarily correspond to individual
tokens. Therefore, these client-side measurements are estimates
of token-level timing.

JCT is measured from request submission until the streaming
response completes.

## 9. Arrival Rate and Throughput

Target QPS is the configured rate used to generate the request
arrival trace.

Realized QPS is calculated using the number of submitted
requests minus one, divided by the observed arrival span.

Achieved throughput is calculated using the number of
successful requests divided by the total benchmark duration.

The benchmark duration includes request submission and the
time required to complete outstanding requests.

Drain time is the elapsed time between the final request
arrival and benchmark completion.

Outstanding requests include both queued and actively
processing requests. They are not equivalent to the actual
server waiting queue.

## 10. Reference QPS Selection

The initial proposed acceptance criteria are:

| Metric | Criterion |
| --- | --- |
| Request success rate | 100% |
| Throughput ratio | At least 0.90 |
| P95 TTFT ratio | At most 2.0 |
| P95 TPOT ratio | At most 1.2 |

The throughput ratio compares achieved request throughput
against the realized arrival rate.

Latency ratios are calculated relative to the lowest tested
arrival rate for the corresponding workload.

The highest tested QPS satisfying these criteria is identified
as a candidate reference QPS.

The candidate must also be reviewed using queueing behaviour,
drain time, KV-cache pressure, and confirmation runs.

These thresholds are proposed experimental criteria and are
not claimed to be prescribed by the PrefillOnly paper.

Finite-workload throughput includes drain time and may
penalize short experiments. This effect must be considered
before finalizing the reference QPS.

If the lowest tested load is already overloaded, lower
arrival rates must be investigated.

If the highest tested rate satisfies all criteria, additional
higher rates may be evaluated.

## 11. Benchmark Arrival Rates

After confirming the reference QPS for each workload, the
following workload intensity multipliers are proposed:

- 0.25x reference QPS.
- 0.5x reference QPS.
- 1x reference QPS.
- 2x reference QPS.
- 3x reference QPS.
- 4x reference QPS.

The same calibrated arrival rates, datasets, and arrival seeds
will be used across B0, E1, E2, and E3 for the primary comparison.

Reference QPS values will not be independently recalibrated
for each implementation in the primary comparison.

## 12. Reproducibility

Each calibration experiment records:

- Git commit and working-tree status.
- Model snapshot path and runtime configuration.
- Dataset checksums.
- Python package versions.
- GPU hardware information and topology.
- Request arrival traces.
- Per-request benchmark results.
- Prefill, decode, and proxy logs.
- Prometheus metrics before and after each condition.
- GPU utilization samples.
- Experiment completion markers.

Incomplete conditions must not be treated as completed
benchmark runs.

A completion marker indicates that the experiment finished
and its results were recorded. It does not imply that all
requests succeeded.

## 13. Limitations

Initial calibration uses one arrival seed per condition.

Additional seeds and repeated experiments are required to
confirm candidate reference rates and evaluate variability.

WL1 contains only 20 independent user arrivals, while WL2
contains 60 requests. Finite-sample effects must be considered
when interpreting latency percentiles and realized QPS.

Calibration results are specific to the selected hardware,
model, inference architecture, and runtime configuration.

## 14. References

- [PrefillOnly paper](https://arxiv.org/abs/2505.07203)
- [PrefillOnly artifact](https://zenodo.org/records/16972909)
