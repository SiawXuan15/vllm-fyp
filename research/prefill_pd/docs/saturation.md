# B0 Saturation Throughput Calibration

## 1. Objective

Measure the saturated request throughput of B0 (unmodified vLLM PDD) for
WL1 and WL2. The mean saturated throughput of each workload becomes its
**reference QPS**. The primary experimental arrival rates are
0.25x, 0.5x, 1x, 2x, 3x and 4x of that reference.

This replaces the latency-threshold reference selection in
[calibration.md](calibration.md) §10. The earlier exploratory calibration
results are retained unchanged as diagnostic evidence (§3).

### 1.1 Relation to PrefillOnly

This normalization adapts PrefillOnly's methodology. It is not an exact
replication. The released artifact (`eval/end_to_end/go.sh`) does the following:

- uses a fixed base QPS per GPU type and workload (H100: 12.0 / 0.16,
  L4: 8.61 / 0.11 for WL1 / WL2);
- scales that base by 0.25, 0.5, 1, 2, 3 and 4 (`bc`, 4 decimal places);
- serves 1-token outputs without PD disaggregation;
- uses seed 0 by default: `benchmark_serving.py --seed` defaults to 0 and
  `client.sh` does not override it; the dataset generator's
  `--shuffle-seed` also defaults to 0.

The artifact does not show how the base values were derived. Following its
default, all saturation runs here use seed 0.

Here, the base is measured: it is the B0 saturated throughput on this
hardware, with PD disaggregation and 16 output tokens. Absolute rates are
therefore not comparable with the paper's. Only the 0.25x–4x load
multipliers are shared.

## 2. Final Primary B0 Configuration

| Parameter | Value |
| --- | --- |
| Output length (WL1 and WL2) | **16 tokens** |
| Prefill `--max-num-seqs` | 64 |
| Decode `--max-num-seqs` | 64 |
| `--max-num-batched-tokens` | 8192 |
| `--max-model-len` | 65536 |
| Warm-up | One 128-token request (unchanged) |
| All other B0 settings | Unchanged ([baseline.md](baseline.md) §4) |

128-token generation is retained for secondary output-length
sensitivity experiments only.

`saturate-b0.sh` refuses to run with any other output length,
sequence limits, batched-token limit or model length.

## 3. Diagnostic Evidence for the Output-Length Decision

### 3.1 Exploratory 128-token calibration

Source: `analyze_bottlenecks.py` summary of PBS jobs
`b0-cal-pilot-26433928`, `b0-cal-low-26434396` and
`b0-cal-refine-26436063`. These used 128 output tokens, 64 sequences per
worker, timed arrivals, arrival seed 0, and one run per condition. All
requests succeeded. "Wait max" is the maximum number of waiting requests in
the worker log samples; "KV max" is the maximum logged GPU KV-cache usage.

WL1 (1000 requests, 50 per user):

| Target QPS | Req/s | Prefill GPU % | Prefill wait max | Decode GPU % | Decode wait max | Decode KV max % | Decode preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.47 | 2.4 | 0 | 8.8 | 6 | 99.9 | 69 |
| 1 | 0.94 | 4.8 | 0 | 17.6 | 104 | 100.0 | 83 |
| 2 | 1.85 | 9.5 | 0 | 35.5 | 135 | 100.0 | 96 |
| 4 | 3.65 | 18.2 | 0 | 64.9 | 167 | 95.5 | 52 |
| 8 | 6.17 | 30.2 | 58 | 97.4 | 123 | 100.0 | 43 |

WL2 (60 requests, 1 per user):

| Target QPS | Req/s | Prefill GPU % | Prefill mean queue s | Prefill time s | Decode GPU % | Decode wait max | Decode preemptions |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.1 | 0.10 | 47.9 | 1.0 | 5.8 | 22.5 | 0 | 0 |
| 0.15 | 0.14 | 68.4 | 2.2 | 6.0 | 32.8 | 0 | 0 |
| 0.2 | 0.17 | 86.0 | 9.3 | 6.6 | 40.2 | 0 | 0 |
| 0.4 | 0.20 | 99.0 | 56.3 | 7.0 | 46.7 | 0 | 0 |

Observations:

- **WL1 at 128 tokens is decode-bound at every tested rate.**
    - The decode KV cache peaks at 95.5–100 %.
    - Decode preemptions occur in every run, and requests queue on the decode worker.
    - The prefill GPU is mostly idle; the local prefix-cache hit ratio is 0.97.
    - Mean decode time per request (6.2–9.3 s) far exceeds mean prefill time (0.18–0.41 s).
- **WL2 is prefill-bound.** Prefill GPU utilization and queueing rise with
  load, and the decode worker shows no waiting or preemption.

### 3.2 Output-length and decode-concurrency diagnostic

NSCC job `26441526.pbs101` (exit status 0, walltime 15m42s) ran three
conditions with the following shared settings:

- WL1, timed arrivals at target 8 QPS, seed 0, 1000 requests;
- prefill max sequences 64;
- the same two-GPU allocation.

All requests succeeded in every condition.

| Metric | Control | Test A | Test B |
| --- | ---: | ---: | ---: |
| Output tokens | 128 | 128 | 16 |
| Decode max sequences | 64 | 128 | 64 |
| Mean TTFT (ms) | 8338.15 | 4554.20 | 1247.07 |
| P95 TTFT (ms) | 19319.95 | 15309.57 | 3891.31 |
| P99 TTFT (ms) | 20344.36 | 19610.86 | 4273.32 |
| Mean TPOT (ms) | 69.73 | 90.63 | 29.48 |
| P99 TPOT (ms) | 84.31 | 132.14 | 57.95 |
| Mean JCT (ms) | 17194.15 | 16064.85 | 1689.47 |
| P99 JCT (ms) | 29406.56 | 32695.03 | 4991.23 |
| Request throughput (req/s) | 6.28 | 6.42 | 7.26 |
| Decode preemptions | 6 | 43 | 0 |
| Peak sampled decode KV occupancy (%) | 99.7 | 99.8 | 42.5 |
| Peak sampled decode waiting requests | 131 | 97 | 5 |
| Peak sampled prefill waiting requests | 2 | 0 | 38 |
| Peak sampled KV fetch waiting to start | 117 | 72 | 0 |

Interpretation:

- **Raising decode concurrency (Test A) does not remove decode-side
  interference.** Mean TTFT falls, but P99 TTFT is nearly unchanged. TPOT
  and P99 JCT worsen, preemptions increase (6 → 43), and the decode KV cache
  stays full.
- **Shortening generation to 16 tokens (Test B) substantially relieved
  decode-side congestion.** Decode KV occupancy peaks at 42.5 %, with no
  preemptions, near-empty decode and KV-fetch queues, and higher
  throughput. Queueing shifts toward the prefill worker (peak 38 waiting),
  which is the component under study.
- **These are workload-configuration effects, not E1 speedups.** All
  three conditions are unmodified B0.

### 3.3 Decision and scope

- 16 output tokens are used for both primary workloads, for consistency.
  The reference rates and all later comparisons then share one definition.
  16 tokens still allow client-side TPOT estimation, which needs at least 2.
- **The 16-token diagnostic was performed only on WL1.** WL2 was
  prefill-bound already at 128 tokens (§3.1). It was not separately
  diagnosed at 16 tokens; its 16-token behaviour is first observed in the
  saturation runs.
- Decode max sequences stay at 64. Raising them to 128 increased preemptions
  and tail latency (Test A).

## 4. Method

### 4.1 Arrival mode and ordering

All requests are submitted at once: every expected arrival time is 0.
Every run uses seed 0, so the client submits requests in one fixed order:

- users in the seed-0 shuffle order of `request_arrivals.py`;
- each user's requests kept together, in seed-0 order.

All three repetitions of a workload replay this identical order. The trace
is regenerated for each repetition and must match the seed-0 trace exactly.
The analyzer also checks that the repetitions' `arrivals.json` files are
byte-identical (same SHA-256).

This is exactly the order of a timed trace with the same seed when user
sessions do not overlap. At reference-scale rates, WL1 user sessions
(50 requests at 0.1 s spacing) mostly do not overlap. For WL2 (one request
per user) it is simply the seed-0 shuffle.

```bash
python research/prefill_pd/workloads/request_arrivals.py \
    --workload wl1 --all-at-once --seed 0 --output arrivals.json
```

**Client submission order does not guarantee server execution order.**
Requests are issued as concurrent tasks, and several things can reorder
them before the scheduler sees them:

- TCP connection setup and the proxy's event loop;
- the proxy's separate prefill and decode HTTP calls;
- the API server's request processing.

The scheduler then applies FCFS to the order in which requests reached it,
subject to chunked prefill, prefix-cache hits and KV-transfer completion.
Only the client-side order is controlled and recorded.

The timed generator (`--qps`) is unchanged and produces byte-identical
traces.

### 4.2 Client-side submission checks

The benchmark client has no concurrency cap:

- aiohttp `TCPConnector(limit=0, limit_per_host=0)`;
- the toy proxy's httpx clients use `max_connections=None` and `timeout=None`.

Per request, the client records:

- `actual_arrival`: the request coroutine starts, before any connection
  work;
- `request_sent`: the complete request is handed to the OS transport.

`request_sent` is taken from aiohttp's `on_request_chunk_sent` trace hook
(aiohttp 3.14.5, as pinned in `requirements-lock.txt`). aiohttp calls that
hook immediately before each synchronous `transport.write()` of a body
chunk, and it coalesces the buffered request headers into the first write.
The client keeps the last call. A JSON request body is written as a
single chunk, so this is the moment the whole request (headers and body)
is handed to the transport.

`request_sent` therefore includes:

- client event-loop scheduling delay;
- TCP connection establishment (no connection pooling limit applies, so
  each concurrent request opens its own connection).

It excludes:

- kernel transmission and network transfer;
- receipt by the proxy.

It does not mean "received by the server". The earlier
`on_request_headers_sent` hook was not used: it fires before the headers
are serialized or written.

Local verification ran `run_benchmark` against an in-process server
sharing the same `perf_counter` clock:

- 300 concurrent WL1-sized (~60 kB) requests;
- 50 requests with an injected 0.3 s TCP-connect delay;
- three 2 MB bodies that the server read slowly.

In every case the hook fired exactly once per request, and
`actual_arrival ≤ request_sent ≤ server handler entry`. The injected delay
appeared in `request_sent − actual_arrival` (0.30–0.32 s). For the slow
reads, `request_sent` preceded the server's completion of body receipt by
about 0.36 s, which confirms "handed to transport", not "received".

The analyzer reports, per run:

- the dispatch span (last `actual_arrival`);
- the send span (last `request_sent`);
- the send lag `request_sent − actual_arrival` (p50, p99, max).

A send span or lag that is large relative to the run duration indicates a
client-side or connection-setup submission bottleneck. Delays in transfer
or in proxy acceptance after `request_sent` are not captured by this
metric.

OS limits that could cap concurrency are handled or recorded:

- **Open-file limits are checked twice.** The proxy holds about one
  inbound and one outbound socket per in-flight request.
- **In the PBS job:** the soft and hard limits are recorded at job start
  and printed to the job log. The soft limit is then raised (never
  lowered) to the hard limit, or to 65536 if the hard limit is unlimited.
  The job refuses to start if the soft limit stays below 4096.
- **In `saturate-b0.sh`:** the same raise-and-check is repeated, so the
  limit also holds when the runner is used outside PBS.
- **`host.txt` records the limits at three points:** job start, runner
  start and effective. On Linux it also records `somaxconn` and
  `tcp_max_syn_backlog`.

### 4.3 Repetitions and isolation

- **Workloads:** WL1 and WL2, using the existing validated datasets unchanged.
  Checksums are verified before any run.
- **Repetitions:** three independent repetitions per workload, with IDs
  `rep1`, `rep2` and `rep3`, all with seed 0. That makes six runs in total.
  The repetitions differ only in run-to-run variation. Request order,
  warm-up and server configuration are identical, and servers are
  restarted for each one.
- **Restarts:** prefill, decode and proxy are restarted for every repetition.
  No prefix-cache state crosses repetitions.
- **GPU isolation:** before servers start and after teardown, the
  assigned GPUs (by UUID) must have no compute processes and less than
  1 GiB used, within 120 s. Otherwise the repetition fails and no new
  servers start on a busy GPU. Snapshots are recorded.
- **Prefix caching** stays enabled, so reuse within a repetition occurs
  naturally. The prefill prefix-cache hit ratio is reported per run.
- **Warm-up:** the 128-token warm-up runs before each repetition and is
  excluded from measurement.
- **Allocation:** all repetitions run sequentially on the same two-GPU PBS
  allocation.

### 4.4 Metric

```text
saturated throughput = successful requests / benchmark duration
```

The duration runs from the first submission to the last completion,
including drain. Per workload, the analyzer reports each repetition, the mean,
the sample standard deviation (n − 1), the minimum and the maximum.

```text
reference QPS = mean saturated throughput over rep1, rep2, rep3 (seed 0)
benchmark QPS = reference QPS x {0.25, 0.5, 1, 2, 3, 4}
```

`saturation-summary.json` stores unrounded floating-point values, and console
output shows 6 significant digits. Round only when creating the experiment
traces, and record the rounded value used.

No latency acceptance criteria are applied. No realized arrival QPS or
throughput/arrival ratio is computed, because the expected arrival interval
is zero.

### 4.5 Validity and publication

A repetition is valid only if all of the following hold:

- it is not listed in `failed-repetitions.txt`;
- `FINISHED` is present and `INCOMPLETE` is absent;
- 100 % of requests succeed;
- every request returns exactly 16 output tokens;
- the results cover every dataset request exactly once;
- every expected arrival is 0;
- the directory's seed is 0 (`config.env` `SATURATION_SEED=0`);
- the arrival trace equals the regenerated seed-0 trace, and is
  byte-identical across the workload's repetitions;
- the benchmark ran without `--limit`.

Reference QPS values and grids are published only when every required
repetition is valid: exactly `rep1`, `rep2` and `rep3` for both WL1 and
WL2. Missing, extra or invalid repetitions all block publication. If any
repetition is invalid or missing, `reference_qps` and `benchmark_qps` are
`null` for **all** workloads, `complete` is `false`, and the analyzer exits
non-zero. Throughput statistics of the valid runs are still reported for
diagnosis.

### 4.6 Observed bottleneck

The saturation bottleneck is measured, not assumed. Per run and per
worker, the analyzer reports:

- mean GPU utilization over the benchmark window;
- maximum waiting and running requests, and samples at the sequence limit;
- maximum KV-cache usage and preemptions;
- maximum KV fetches waiting to start;
- mean queue, prefill, decode and NIXL transfer times.

The final report must state the observed bottleneck for each workload from
these indicators. It must not assume the system is prefill-limited. The
WL1 diagnostic (§3.2) only shows where queueing moved at 8 QPS, not where
it sits at saturation.

## 5. Running

On NSCC, create `$HOME/fyp/saturation.env` from
`research/prefill_pd/configs/saturation.env.example` (defaults:
`RESULTS_ROOT=$HOME/fyp/results`,
`WORKLOAD_PYTHON=$HOME/.venvs/prefill-workloads/bin/python`). Then submit:

```bash
qsub $HOME/fyp/vllm-fyp/research/prefill_pd/scripts/saturate-b0.pbs
```

The PBS job runs on `normal` under project `personal-siaw0013`, requesting
`select=1:ngpus=2` and 3 h walltime. Earlier jobs of this shape were routed
to `g2`. The job then does the following:

1. captures the PBS-assigned `CUDA_VISIBLE_DEVICES` (exactly two GPUs) and
   resolves each entry to a UUID;
2. sources `$HOME/fyp/activate-build.sh`;
3. changes to `$HOME/fyp/vllm-fyp`;
4. sources `$HOME/fyp/b0.env` and `$HOME/fyp/saturation.env`;
5. sets `PREFILL_GPU` and `DECODE_GPU` to the assigned UUIDs;
6. runs `saturate-b0.sh $HOME/fyp/results/b0-saturate-$PBS_JOBID`.

`calibration.env` is not sourced, because it sets `OUTPUT_LEN=128` and timed QPS
lists. Paths can be overridden with `qsub -v REPO_DIR=...,SITE_SETUP=...,B0_ENV=...,SATURATION_ENV=...`.

Walltime: diagnostic job `26441526` ran three WL1 conditions, each with its own
server restart, in 15m42s (about 5 min per condition at 8 QPS). Saturated
WL1 should be shorter, and WL2 at roughly 0.2 req/s takes about 5 min plus
startup. About 45 min is expected for six repetitions. The 3 h limit also
covers a 120 s GPU-idle wait and `BENCHMARK_TIMEOUT=1800` s for a slow
repetition.

To re-analyze without overwriting an existing summary:

```bash
$WORKLOAD_PYTHON research/prefill_pd/analysis/analyze_saturation.py \
    --results-dir RESULT_DIR --output NEW_SUMMARY.json
```

## 6. Recorded Artifacts

Job directory (`b0-saturate-$PBS_JOBID/`):

- `git-commit.txt`, `git-status.txt`;
- `config.env`, including `ARRIVAL_MODE`, `SATURATION_SEED`,
  `SATURATION_REPETITIONS` and output length;
- `host.txt`: host, PBS job, assigned devices, open-file limits (job
  start, runner start, effective) and socket backlog;
- `gpu-info.txt`, `gpu-topology.txt`, `gpu-inventory.csv`;
- `vllm-version.txt`, `vllm-environment.txt`, `workload-environment.txt`,
  `dataset-checksums.txt`;
- `saturation-analysis.txt`, `saturation-summary.json`, and
  `failed-repetitions.txt` if any repetition failed;
- `FINISHED`, written only if every repetition succeeded and all are valid.

Per repetition (`wl{1,2}-saturation-seed0-rep{1,2,3}/`):

- `arrivals.json`, `arrival-generation.log`, `benchmark-command.sh`;
- `result.json`: per-request results with `actual_arrival` and
  `request_sent`, the duration and the wall-clock window;
- `benchmark.log`, `analysis.txt`;
- prefill, decode and proxy logs; `console.log`; `warmup.json`;
- Prometheus metrics before and after the benchmark for both workers;
- GPU samples during the benchmark, and GPU state at four points: before
  start (idle check), before the benchmark, after the benchmark and after
  cleanup (idle check);
- `started-at.txt`, `finished-at.txt`, `benchmark-exit-code.txt`;
- `FINISHED` or `INCOMPLETE`.

Result directories are created with `mkdir` and are never reused.

## 7. Limitations

- **All-at-once submission measures capacity with a full queue.** The
  experiments use open-loop Poisson user arrivals, so rates above 1x are
  intentionally overloaded and must be reported as such.
- **Finite workloads include ramp-up and drain tails.** This matters most
  for WL2 (60 requests), where one slow request strongly affects duration.
- **Prefix-cache reuse may differ from the timed traces** when user sessions
  overlap (higher multiples). Compare the reported prefix-cache hit ratios.
- **Repetitions measure run-to-run variability only.** Request order,
  datasets and server seed are fixed, so the standard deviation does not
  capture sensitivity to request ordering.
- **The output-length diagnostic covered WL1 only** (§3.3).
- **Orderly cleanup on SIGTERM is immediate during the benchmark.** In other
  phases it can be deferred until the current step returns: the warm-up
  request (up to 180 s) or short sleeps. At walltime, PBS terminates all job
  processes regardless.
- **Results are hardware- and revision-specific.** They apply to
  2 x A100-SXM4-40GB, Llama-3.1-8B BF16 and this vLLM revision.

## 8. Results

NSCC job `26443289.pbs101` completed all six repetitions validly. The
authoritative values are the unrounded floats in
`$HOME/fyp/results/b0-saturate-26443289.pbs101/saturation-summary.json`. The
values below are rounded for reading only.

| Workload | rep1 | rep2 | rep3 | Mean (reference QPS) | SD |
| --- | ---: | ---: | ---: | ---: | ---: |
| WL1 | 23.4771 | 23.4791 | 23.5067 | 23.4876 | 0.016579 |
| WL2 | 0.204976 | 0.204870 | 0.204919 | 0.204922 | 0.0000530402 |

[official-b0.md](official-b0.md) freezes the resulting benchmark grid
(0.25x–4x) into committed traces and a manifest. Every variant uses this B0
reference, rather than its own saturation point. This deviates from
PrefillOnly, which scales each system from a fixed base rate; see
official-b0.md §2.
