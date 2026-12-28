# Official B0 Benchmark (seed 0)

## 1. Objective and scope

This campaign measures compiled B0 (unmodified vLLM PD disaggregation) on
WL1 and WL2 at six load levels with three repetitions, for 36 runs in total.
Its outputs are the B0 reference numbers for later comparison with E1–E3.

The current campaign is **`b0-official-seed0-v2`**. It replaces
`b0-official-seed0`, whose rep1 was affected by an HTTP keep-alive race in the
upstream toy proxy. Those rep1 results are kept as preliminary pre-fix
measurements and are never mixed with v2 (§10).

Scope:

- **Compiled B0 only.** Workers use vLLM's default `torch.compile` and CUDA
  graphs (`enforce_eager=False`), with the frozen configuration in
  [saturation.md](saturation.md) §2.
- **No eager B0 control yet.** E1 currently requires `--enforce-eager`. Until
  E1's compatibility with compilation has been investigated, a B0-eager
  control matrix is deferred. Compiled B0 is therefore not a matched baseline
  for an eager E1.
- **Unchanged inputs.** The B0 configuration, the saturation calibration,
  earlier diagnostic results, the model, the environment and the compiled
  artifacts are all unchanged. This campaign adds new results only.

## 2. Load reference

Offered QPS for every condition equals the B0 saturated throughput (NSCC job
`26443289.pbs101`, [saturation.md](saturation.md) §8) multiplied by a load
factor. The same absolute QPS values will be used for B0, E1, E2 and E3.

This intentionally differs from PrefillOnly. PrefillOnly scales each system
from a fixed per-GPU base rate. Here every variant shares the **B0** reference,
not its own or an optimized system's saturation point. As a result:

- "1x" means B0's saturated throughput for every variant;
- an optimized variant's gain shows as lower latency or higher achieved
  throughput at the same offered load;
- the load axis is not re-normalized per variant.

QPS values are the unrounded `benchmark_qps` floats from
`saturation-summary.json`. The rounded values below are for reading only.

| Load | WL1 QPS | WL2 QPS |
| --- | ---: | ---: |
| 0.25x | 5.87191 | 0.0512304 |
| 0.5x | 11.7438 | 0.102461 |
| 1x | 23.4876 | 0.204922 |
| 2x | 46.9753 | 0.409843 |
| 3x | 70.4629 | 0.614765 |
| 4x | 93.9505 | 0.819687 |

## 3. Frozen conditions

`workloads/freeze_official_conditions.py` takes the saturation summary and
writes three things, none of which may overwrite an existing file:

- `workloads/official-traces/{wl1,wl2}-x{0.25,…,4}-seed0.json`: the 12 timed
  arrival traces, from `request_arrivals.generate_arrivals(dataset, qps,
  seed=0)`;
- `workloads/official-traces/SHA256SUMS`;
- `configs/official-conditions.json`, the manifest. It records:
    - for each condition: offered QPS, request count, trace path, trace SHA-256,
    trace span and trace-realized QPS;
    - the per-repetition run order;
    - the frozen B0 configuration;
    - the dataset and client/generator SHA-256s;
    - the source summary's SHA-256 and reference QPS.

`--verify` regenerates everything in memory and compares it byte for byte with
the committed files. It ignores only the summary's path, which differs between
machines.

The manifest contains no commit hash. A file cannot pin the commit that
contains it. Instead, the expected campaign commit is passed at submission
(`EXPECTED_COMMIT`), checked before any run, and recorded in every attempt.

### 3.1 Arrival model

The original WL1/WL2 arrival model is used unchanged:

- users arrive as a Poisson process at rate `qps / mean requests per user`;
- each user's requests follow at a fixed 0.1 s spacing.

For WL1, with 50 requests per user, the spacing caps how quickly requests can
arrive. The rate the trace actually realizes therefore falls below the offered
rate as load increases:

| WL1 load | Trace span (s) | Realized QPS | Realized / offered |
| --- | ---: | ---: | ---: |
| 0.25x | 185.3 | 5.39 | 0.918 |
| 0.5x | 95.1 | 10.50 | 0.894 |
| 1x | 50.0 | 19.98 | 0.851 |
| 2x | 27.5 | 36.39 | 0.775 |
| 3x | 19.9 | 50.12 | 0.711 |
| 4x | 16.2 | 61.76 | 0.657 |

WL2 has one request per user, so its ratio is 0.975 at every level. The table
was computed locally from rounded QPS; the manifest holds the exact values.

QPS is **not** adjusted to compensate. Instead, four rates are reported
separately:

- **offered QPS:** the load-factor target;
- **trace-realized QPS:** `(N − 1) / trace span`;
- **dispatch QPS:** the same formula, using the client's measured
  `actual_arrival` times;
- **achieved throughput:** successful requests divided by benchmark duration,
  including the drain.

### 3.2 Run order

Each repetition runs all 12 conditions in its own deterministic shuffled
order. The order uses `random.Random(order_seed)`, with order seeds 1, 2 and
3. These seeds are separate from the arrival seed, which stays 0. Interleaving
the conditions spreads slow drift, such as thermal or node effects, across
load levels instead of aligning it with them. The same orders apply to every
variant.

| Rep | Order |
| --- | --- |
| rep1 | wl2-x0.5 wl2-x4 wl1-x0.25 wl2-x1 wl1-x4 wl2-x0.25 wl1-x2 wl2-x3 wl1-x3 wl1-x0.5 wl2-x2 wl1-x1 |
| rep2 | wl2-x2 wl2-x4 wl1-x2 wl1-x3 wl2-x0.5 wl2-x0.25 wl2-x1 wl1-x1 wl1-x4 wl2-x3 wl1-x0.5 wl1-x0.25 |
| rep3 | wl1-x0.5 wl2-x0.5 wl2-x3 wl1-x0.25 wl2-x0.25 wl2-x4 wl1-x3 wl1-x4 wl1-x1 wl2-x1 wl2-x2 wl1-x2 |

## 4. Execution

`scripts/run-b0-official.sh CAMPAIGN_ROOT` runs one repetition. Each PBS job
(`scripts/run-b0-official.pbs`) runs one repetition of 12 runs. Before
creating any output, the driver checks that:

1. `HEAD` equals `EXPECTED_COMMIT` (full 40-character hash), and tracked files
   are unmodified;
2. the B0 configuration matches the manifest, including
   `GPU_MEMORY_UTILIZATION=0.90`, `DTYPE=bfloat16` and `BASELINE_COMMIT`;
3. in preflight, the traces, the client and generator code, the research proxy
   and the launcher (`serve-b0.sh`), and the datasets match their manifest
   checksums;
4. the ports and GPU UUIDs are correct, and the soft open-file limit is at
   least 4096. The runner raises the soft limit but never lowers it;
5. `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` is unset or 5, so the proxy's 2 s keep-alive
   stays below the server's;
6. `CAMPAIGN_ROOT` is named after the manifest's campaign ID, and an existing
   root carries a matching `campaign.json` (§10.3).

Each run is executed in a child process, as follows:

1. Check that the ports are free and the assigned GPUs are idle.
2. Start prefill and decode, wait for `/health`, then start the proxy and wait
   for `/healthcheck`.
3. Send the 128-token warm-up.
4. Copy the frozen trace and verify its SHA-256 again.
5. Capture metrics, start GPU sampling and run the benchmark.
6. Check that all three servers are still alive.
7. Capture metrics again, record the log sizes
   (`log-offsets-at-shutdown.json`), clean up, and confirm the GPUs are idle.
8. Write `FINISHED`.

On failure or SIGTERM, all server process groups are terminated, and the
attempt is marked `INCOMPLETE`.

### 4.1 Layout and attempts

```text
CAMPAIGN_ROOT/            named b0-official-seed0-v2
  campaign.json           campaign ID, written when the root is created
  jobs/<PBS_JOBID>/       commit, status, config, environment, GPU inventory,
                          host + nofile limits, manifest copy, plan.tsv,
                          runs.tsv, campaign-status.{json,txt,csv}, FINISHED
  runs/<run_id>/          run_id = <condition>-seed0-<rep>, e.g. wl1-x2-seed0-rep3
    attempt-NN-<PBS_JOBID>/
```

- Every attempt is kept.
- `NN` is the number of existing attempts plus one. The directory is created
  with `mkdir`, so nothing is overwritten.
- A run that already has an execution-valid attempt is skipped. Resubmitting
  a repetition therefore retries only missing or execution-invalid runs.

Each attempt directory contains:

- `attempt.json`, `config.env`, `git-commit.txt`, `git-status.txt`,
  `dataset-checksums.txt` and `code-sha256.json`;
- `arrivals.json`, `benchmark-command.sh`, `result.json`, `benchmark.log` and
  `analysis.txt`;
- worker and proxy logs, `log-offsets-at-shutdown.json`, `console.log` and
  `warmup.json`;
- metrics before and after the benchmark;
- GPU samples, plus GPU state at four points;
- timestamps and `benchmark-exit-code.txt`;
- `validation.json` and `validation.txt`;
- `FINISHED` or `INCOMPLETE`.

## 5. Execution validity versus request success

These are separate properties.

**Execution validity** asks whether the run was carried out as specified.
`analysis/analyze_official.py --validate-attempt` requires all of the
following:

- `FINISHED` is present, `INCOMPLETE` is absent, and the benchmark exited 0;
  every server was still alive after the benchmark;
- `attempt.json` matches the directory (condition, repetition and run
  identity);
- the commit equals the expected commit, and the tracked tree was clean;
- the B0 configuration matches the frozen values;
- dataset checksums are OK, and the client/generator SHA-256s match the
  manifest;
- `arrivals.json` is byte-identical to the frozen trace;
- `result.json` has exactly N results:
    - each request index appears exactly once;
    - expected arrival times equal the trace;
    - the output length is 16, with no `--limit` and a positive duration;
- every successful request produced exactly 16 tokens;
- the warm-up returned 128 tokens;
- metrics and GPU-idle snapshots exist;
- both worker logs show `enforce_eager=False`;
- the proxy log shows `PD_PROXY_CONFIG` with `keepalive_expiry_s` equal to
  the manifest's value (2.0).

**Request success** is the completion rate of an execution-valid run.

Rules:

- An execution-invalid attempt is an infrastructure failure. Its run may be
  repeated; the attempt is kept and its reasons are recorded.
- An execution-valid run whose requests fail because of the system, such as
  overload timeouts or errors under load, is a **legitimate result**. It is
  not rerun and not discarded, and it is reported with its completion rate,
  failure count and the most common errors.
- Latency (TTFT, TPOT and JCT: mean, P50, P95 and P99) is computed over
  successful requests only, and each statistic reports its sample count `n`.
  Achieved throughput counts successful requests only.
- Each run uses its **first** execution-valid attempt by attempt number,
  never the best-performing one. Later valid attempts are listed as
  `valid-not-selected`.
- A **complete campaign** means that all 36 runs have a selected attempt. A
  **campaign with 100% request success** additionally requires a completion
  rate of 1 for every selected run. These are reported separately
  (`complete`, `all_requests_succeeded`, `runs_with_request_failures`).

Flags do not affect validity but are reported:

- `request_failures`;
- `client_limited`: the P99 of `request_sent − actual_arrival` exceeds 1 s;
- failure classes from §10.2: `proxy_transport_error`,
  `proxy_upstream_error`, `kv_lease_expiry_potentially_explained_by_proxy`,
  `kv_lease_expiry_unexplained`, `nixl_transfer_failure` and
  `request_failure_unattributed`.

The pre-fix analyzer's single `{prefill,decode}_nixl_errors` flag combined
lease expiry with transfer failures. It has been replaced by these classes.
The underlying metrics (`nixl_failed`, `nixl_expired`,
`nixl_late_notifications` and the rest) are still reported unchanged.

## 6. Report

To produce the report:

```bash
$WORKLOAD_PYTHON research/prefill_pd/analysis/analyze_official.py \
    --expected-commit "$EXPECTED_COMMIT" --campaign-root "$CAMPAIGN_ROOT" \
    --output NEW_SUMMARY.json
```

This writes three files: `NEW_SUMMARY.json`, `NEW_SUMMARY-runs.csv` (one row
per selected run) and `NEW_SUMMARY-conditions.csv`. Each condition gets the
mean, SD, min and max over its selected repetitions, plus the latency sample
counts.

The command exits 1 if the campaign is incomplete unless
`--allow-incomplete` is given. It never overwrites an existing output.

Per-run worker indicators:

- GPU utilization and memory;
- KV usage and KV capacity (`num_gpu_blocks × block_size` from
  `cache_config_info`);
- waiting and running requests, and samples at the sequence limit;
- preemptions;
- queue, prefill and decode times;
- local and external prefix-cache hit ratios;
- NIXL transfers, bytes, transfer time, and failed, failed-notification or
  expired counts.

Each run also carries a `failure_classification` (§10.2). Its counts appear
in the runs CSV as `proxy_transport_errors`, `proxy_decode_leg_errors`,
`kv_expired_requests`, `nixl_transfer_failures` and
`client_error_categories`.

## 7. Running on NSCC

### 7.1 Freeze the conditions

The freeze needs the authoritative summary at
`$HOME/fyp/results/b0-saturate-26443289.pbs101/saturation-summary.json`. Run
it on NSCC, or copy the summary to the Mac first. Then:

```bash
$WORKLOAD_PYTHON research/prefill_pd/workloads/freeze_official_conditions.py \
    --saturation-summary SUMMARY
git add research/prefill_pd/configs/official-conditions.json \
    research/prefill_pd/workloads/official-traces
git commit -s -m "Freeze official B0 benchmark conditions"
```

To regenerate the manifest after a provenance change, as for v2, delete it
and run the freeze again. Existing traces are reused only if they are
byte-identical; otherwise the freeze refuses.

### 7.2 Verify and submit

On NSCC, after `git pull`:

```bash
cd $HOME/fyp/vllm-fyp
# official.env must set CAMPAIGN_ROOT=$HOME/fyp/results/b0-official-seed0-v2
cp research/prefill_pd/configs/official.env.example $HOME/fyp/official.env
$HOME/.venvs/prefill-workloads/bin/python \
    research/prefill_pd/workloads/freeze_official_conditions.py --verify \
    --saturation-summary $HOME/fyp/results/b0-saturate-26443289.pbs101/saturation-summary.json
COMMIT=$(git rev-parse HEAD)
PBS=research/prefill_pd/scripts/run-b0-official.pbs
J1=$(qsub -v REPETITION=rep1,EXPECTED_COMMIT=$COMMIT "$PBS")
```

Submit rep1 alone as the pilot. Its runs count as official results if they
are execution-valid. After reviewing the pilot, chain the remaining
repetitions:

```bash
J2=$(qsub -W depend=afterany:$J1 -v REPETITION=rep2,EXPECTED_COMMIT=$COMMIT "$PBS")
J3=$(qsub -W depend=afterany:$J2 -v REPETITION=rep3,EXPECTED_COMMIT=$COMMIT "$PBS")
```

To retry a repetition's execution-invalid runs, submit the same command
again; valid runs are skipped. `afterany` is used so that a job with one
invalid run does not block the next repetition.

### 7.3 Budget

Budget per repetition:

- benchmark time is about 8 min for WL1 and 50 min for WL2;
- per-run overhead is about 2.7 min, so about 32 min for 12 runs;
- the expected total is 1.6–2.0 h within the 3 h walltime.

Across the three jobs, that is 9.2–12 GPU-h, or 590–768 SU at 64 SU per
GPU-hour (two GPUs). If charging is based on requested walltime instead, the
upper bound is 18 GPU-h, or 1152 SU. The charging policy is still to be
confirmed.

## 8. Testing

`tests/run_official_regression.py` runs the real freeze, runner and analyzer
against CPU stub servers. `tests/test_research_proxy.py` and
`tests/test_error_classification.py` cover the proxy fix and failure
attribution. See [tests/README.md](../tests/README.md).

## 9. Limitations

- Rates above 1x are intentionally overloaded and must be reported as such.
- For WL1, the trace-realized rate is 0.66–0.92 of the offered rate (§3.1).
- Repetitions measure run-to-run variability only; arrival order is fixed
  by seed 0.
- Compiled B0 is not a matched baseline for an eager E1 (§1).
- SIGTERM cleanup is immediate only during the benchmark, as described in
  [saturation.md](saturation.md) §7.
- The saturation calibration used the upstream toy proxy (§10.4).

## 10. Proxy keep-alive fix (campaign v2)

### 10.1 Cause

During rep1 of `b0-official-seed0`, some requests failed intermittently with
HTTP transport errors at the proxy. The evidence pointed to a keep-alive race
on the decode leg. The code confirms that it is possible:

- `vllm serve` passes `timeout_keep_alive=VLLM_HTTP_TIMEOUT_KEEP_ALIVE`
  (default 5 s) to uvicorn. The server closes an idle connection after 5 s.
- The toy proxy
  (`tests/v1/kv_connector/nixl_integration/toy_proxy_server.py`) creates both
  HTTPX pools with `Limits(max_connections=None,
  max_keepalive_connections=None)`. `keepalive_expiry` therefore keeps the
  HTTPX default of **5.0 s**, equal to the server timeout.
- httpcore checks whether a pooled connection is still readable before reusing
  it, which normally catches a connection the server has already closed. When
  the server is busy, however, uvloop runs due timers before it polls I/O. The
  server can then close a connection whose next request has already been sent.
  The proxy sees `httpx.ReadError` or `RemoteProtocolError`. On the decode leg
  the response has already started, so the client receives a truncated stream.
- The prefill KV of that request is never fetched. Its NIXL lease expires
  after `kv_lease_duration` (default 30 s) and is counted in
  `nixl_num_kv_expired_reqs`. This is not a NIXL transfer failure.

`tests/reproduce_keepalive_race.py` reproduces the race locally. It uses a
uvloop server with `timeout_keep_alive=5` and periodic event-loop stalls, and
clients reuse idle connections after 4.90–5.00 s. In four local runs on the
Mac, the toy proxy's limits failed 23, 72, 30 and 63 times out of 600, all
with `httpx.ReadError`. `keepalive_expiry=2.0` failed 0 out of 600 every
time. This shows the mechanism exists; it does not prove that it caused every
rep1 failure.

### 10.2 Fix and failure attribution

- **Research proxy.** `proxy/research_proxy.py` is a copy of the upstream toy
  proxy; it records the upstream SHA-256. The only behavioral change is
  `keepalive_expiry=2.0` on both the prefill and decode HTTPX clients. Every
  other client and pool setting is unchanged, and a test compares them with
  the upstream proxy field by field. There are no retries.
- **Upstream files unchanged.** The upstream proxy and the vLLM source are
  unchanged. `serve-b0.sh` now starts the research proxy, and both files are
  in the manifest's `code_sha256`.
- **Proxy logging.** The proxy logs its configuration once (`PD_PROXY_CONFIG`)
  and writes one `PD_PROXY_ERROR` JSON line per failed upstream call. Each
  line records the leg, the kind (`transport`, `http_status` or `other`), the
  exception type and the HTTP status. The error is then re-raised as before.
- **Failure attribution.** `analysis/error_classification.py` keeps three
  sources apart:
    - **proxy errors**, from `PD_PROXY_ERROR` lines, per leg. For pre-fix logs
    from the upstream proxy, errors are counted from its tracebacks, with
    leg-level detail only;
    - **KV lease expiry**, from `nixl_num_kv_expired_reqs` and
    "Releasing expired KV blocks". When the expiry count is at most the
    number of decode-leg proxy errors, it is reported as *potentially*
    explained by them (`potentially_explained_by_decode_proxy_errors`).
    That is a comparison of counts. It is consistent with causation but
    does not prove it without request-level correlation;
    - **NIXL transfer failures**, from `nixl_num_failed_transfers` plus
    `nixl_num_failed_notifications`.

  Client errors are also grouped, for example as `truncated_stream`,
  `http_status` or `connection`.
- **Validity policy unchanged.** Failure classes are reported flags only. A
  run with proxy transport errors remains execution-valid if it meets §5. It
  is reported with its completion rate and classes, and it is never rerun
  selectively.
- **Runtime and shutdown windows.** The runner records each log's size just
  before stopping the servers. Errors after that point come from the orderly
  shutdown. They are reported as `shutdown_log_errors` and never count as
  runtime errors or crashes. For older attempts without offsets, the first
  "Shutting down" line marks the boundary, and the window is reported as
  `inferred`. A runtime crash is still defined by the liveness check after
  the benchmark.

### 10.3 Campaign separation

- **Root naming.** The manifest's campaign ID is now `b0-official-seed0-v2`
  (schema 2). The runner accepts only a `CAMPAIGN_ROOT` with that name.
- **Marker file.** A new root gets a `campaign.json` marker. An existing root
  without the marker, or with a different campaign, is refused by the runner
  and by the report.
- **Pre-fix results.** `$HOME/fyp/results/b0-official-seed0` is left
  untouched as preliminary pre-fix data. Its manifest, schema 1, remains in
  git history at `87d007ab69`.
- **Unchanged conditions.** The frozen QPS grid, the 12 seed-0 traces (still
  byte-identical, with the same `SHA256SUMS`), the run orders, the datasets
  and the B0 server configuration are all unchanged. Only the manifest's
  campaign ID, schema, description, proxy fields and code provenance changed.

### 10.4 Saturation calibration

The saturation runs used the upstream toy proxy. All six runs completed 100%
of their requests, so no failed request affected the reference QPS. Apart from
the race, the keep-alive setting only changes how often the proxy opens a
new localhost connection, which costs well under a millisecond. The reference
is therefore used unchanged.

## 11. Retrospective validation and final analysis

`analysis/retrospective_official.py` re-validates a finished campaign and
produces the final B0 tables. It is read-only:

- it uses the same selection as §5 (first execution-valid attempt), by calling
  `analyze_official.py` internally;
- it records the SHA-256, size and mtime of every campaign file before and
  after the analysis, and exits 2 if anything changed;
- it writes only to a new `--output-dir` outside the campaign root and never
  overwrites;
- it starts no server and needs no GPU (`scripts/retrospective-b0-official.pbs`).

What it checks and reports:

| Area | Content |
| --- | --- |
| Arrival accuracy | `actual_arrival − expected_arrival` and `request_sent − actual_arrival`: mean, P50, P95, P99, max; late counts (> 10 ms, 100 ms, 1 s); order inversions |
| Dispatch | trace, dispatch and send QPS; dispatch / trace and dispatch / offered; peak 1 s rates; drain time |
| Environment | per repetition: commit, vLLM version, package versions and environment hashes, model snapshot (path revision and, with `--inspect-model`, blob links; weights are never read), GPU name, architecture, driver, CUDA, clocks, power limit, prefill–decode GPU link (`nvidia-smi topo -m`), runtime config; per run: engine config hash, KV cache size and attention backend from the worker logs |
| NIXL metrics | each counter per run and role is `zero`, `nonzero`, `missing`, `missing_before`, `missing_after` or `counter_reset`. NixlConnector registers its counters at 0, so `missing` means not recorded, never zero |
| Across repetitions | mean, sample SD (n − 1), CV, Student-t 95% CI, min and max of per-run TTFT, TPOT and JCT (mean, P50, P95, P99) and throughput, each with its n; pooled request-level percentiles |
| Workers | GPU utilization (mean, P50, P95, busy fraction), memory, KV capacity, KV usage, running and waiting requests, samples at the sequence limit, preemptions, queue and prefill times, prefix-cache and cached-token ratios |
| Variability | CV and relative range per condition and metric (flag > 10%); per-repetition normalized deviation of TTFT, TPOT, JCT and throughput (screen > 5%) |
| Bottlenecks | approximate TTFT decomposition (below) and an indicative label with its criteria and evidence |
| Issues | detected problems and standing design caveats that affect the E1 comparison, by severity |

Scheduler statistics come from worker log lines (every 10 s) inside the
benchmark window. Lines are matched by timestamp against `started-at.txt`
and the benchmark's `start_unix`/`end_unix`. They are indicative only.

**Metric priority.** TTFT and TPOT are the primary evaluation metrics; JCT
and throughput are secondary; dispatch timing validates the offered load;
worker resource measurements (GPU utilization, KV usage, queueing,
preemptions, NIXL times, prefix-cache hits) are diagnostic context, not
outcomes. `report.md` and `table_primary.csv`, `table_secondary.csv` and
`table_diagnostic.csv` follow this order, `variability.csv` carries a
`metric_class` column, and high CV is a major issue for primary metrics and
a minor one for secondary metrics.

**Variability screens are descriptive.** "About 2 SD" in the issue list is a
rough resolvability guideline for a B0–E1 difference with 3 repetitions, not
a formal significance test. The repetition screen flags a repetition whose
mean relative deviation (`*_mean_rel_dev`) exceeds 5% for any of TTFT mean
and P99, TPOT mean and P99, JCT mean and throughput; the `*_n` columns count
the runs averaged and are not compared with the threshold.

**Confidence intervals.** Each condition's 95% CI is
`mean ± t(0.975, n − 1) · SD / √n` over its per-run statistics, using
Student's t (tabulated for df = 1–30). With n = 3, t = 4.303 and the
half-width is about 2.48 SD. No interval is computed for n < 2 or beyond the
table; a normal value is never substituted. The intervals describe
run-to-run variability across repetitions under the fixed arrival seed 0,
not uncertainty over arrival patterns.

**Missing data.** A value that could not be measured is `null` in JSON and
empty in CSV, never 0. Every aggregate reports `n` (available observations)
and `n_missing`; the table marks reduced n as `(n=k)` and unavailable values
as `n/a`. Flags such as `client_limited`, `git_status_clean` and
`datasets_ok` are `true`, `false` or `null` (unknown): a missing input never
counts as the absence of a problem. Each condition records `runs_valid`,
`runs_expected` and a `data_status` (`complete`, `incomplete (k/N runs)` or
`no valid runs`); a condition without valid runs keeps every statistic
unavailable, and an incomplete campaign is flagged at the top of `report.md`
and as a critical issue.

**TTFT decomposition (approximate).** `measured_ms` holds the client TTFT
mean (successful requests) and worker histogram means (all requests between
the metric snapshots). `derived_ms` holds two differences of those means:
`prefill_other = prefill e2e − queue − compute` and
`unattributed_residual = client TTFT − prefill e2e − decode TTFT`. The
residual combines proxy and HTTP time, tokenization and differences in clock
origin and request population. It is not a measurement of proxy overhead,
and negative values are kept. Negative residuals, prefill components that
exceed prefill e2e, residuals above half the client TTFT and differing
request populations are flagged as inconsistencies. The first three block
attribution: such a run has `usable_for_attribution: false` and no
`largest_component`, in the per-run JSON and in `runs.csv`.

**Bottleneck labels** are indicative heuristics from fixed thresholds: they
are neither causal findings nor statistical tests. They
combine client limitation, preemptions, overload (throughput / dispatch
< 0.95 or last-decile / first-decile TTFT > 2) and prefill queueing with the
largest approximate TTFT component. Only complete decompositions without a
negative residual, an over-full prefill split or differing request
populations name a component; the label states `(breakdown from k/n runs)`
when fewer runs qualify. A criterion that cannot be evaluated makes the label
"insufficient data", listing what is missing.

**TPOT measurement.** The client computes TPOT as (last text-chunk time −
first text-chunk time) / (output tokens − 1), timed as each streamed line
arrives, after the proxy. With 16 output tokens the divisor is 15, but fewer
than 15 token-to-token intervals may be observed: a chunk can carry several
tokens, and chunks with empty text are not timed, which moves the first or
last timestamp. Greedy decoding with fixed prompts does not guarantee
identical tokens or chunk boundaries across runs or between B0 and E1, and
the client does not record chunk counts, so these effects cannot be
quantified from existing results. The definition is kept as frozen. TPOT
starts after the first token, so queueing, prefill and KV transfer fall in
TTFT; all streamed tokens come from the decode worker. The 16-token setting
is a prefill-heavy experimental adaptation, not an exact replication of
PrefillOnly; a 128-token supplementary study is deferred until the TPOT
evidence from the official campaign has been reviewed.

**TPOT investigation (exploratory).** `analysis/tpot_investigation.py` is a
read-only companion for TPOT variability (default focus `wl1-x2`; the PBS job
`scripts/tpot-investigation-b0.pbs` uses `wl1-x1 wl1-x2 wl1-x3`). For every
condition it compares the between-repetition SD of TPOT mean, P95 and P99
with the within-run bootstrap SE under three schemes: independent requests;
whole users (WL1 users share a prompt prefix and spacing); and fixed
arrival-time blocks (`--block-seconds`, default 2 s). Requests that share
decode batches or arrive close together are correlated, which the request
scheme ignores, so its SE is likely too small. Cluster schemes need at least
10 clusters (WL1 2× has 20 users and 14 two-second blocks), and with so few
clusters their SE is itself imprecise. The reference range for SD/SE with 3
runs, 0.16–1.92, assumes independent runs, a normally distributed statistic
and a true SD equal to the within-run SE (chi-square, 2 df). It is an
assumption-dependent screen, not a test: a ratio inside it does not
establish that there is no run-level effect.

For focus runs the script reports the TPOT distribution, slowest requests,
TPOT by arrival decile, client-observed decode concurrency (a proxy for
decode batch size) and its rank correlation with TPOT, decode-worker
inter-token latency, time-per-output-token and tokens-per-step histograms
(bucket-interpolated), the derived client − server TPOT gap, and worker
diagnostics. `report.md` lists hypotheses separately from observations and
asserts none.

**Running on NSCC.** `scripts/retrospective-b0-official.pbs` sets no queue,
project or resources. Copy them from a CPU-only analysis job that already ran
successfully on the cluster, and pass them on the `qsub` command line. The
script refuses to run if PBS assigns it a GPU.

```bash
$WORKLOAD_PYTHON -B research/prefill_pd/analysis/retrospective_official.py \
    --campaign-root "$CAMPAIGN_ROOT" --expected-commit "$EXPECTED_COMMIT" \
    --output-dir NEW_DIR_OUTSIDE_CAMPAIGN [--inspect-model]
```

## 12. Final B0 results presentation

All 36 runs of `b0-official-seed0-v2` (19,080/19,080 successful requests) are
the final B0 baseline. No additional GPU runs are planned for B0; the raw
results, frozen QPS grid and benchmark settings are unchanged.

`scripts/b0-final-analysis.pbs` (CPU-only: 1 CPU, 4 GB, queue `normal`,
project `personal-siaw0013`, 30 min) regenerates the retrospective with the
corrected analysis (§11) and then runs `analysis/b0_figures.py`, which reads
only the retrospective output (and, optionally, a TPOT investigation's
`tpot_uncertainty.csv`) and never opens the campaign. It writes, for WL1 and
WL2 separately across the six load levels:

| Class | Tables (`table_<wl>_<class>`, CSV/Markdown/LaTeX) | Figures (`fig_<wl>_<class>.svg`) |
| --- | --- | --- |
| Primary | TTFT and TPOT: mean, P95, P99 | the same, one panel per metric |
| Secondary | JCT mean and P99; achieved throughput | JCT; throughput against the offered-QPS line |
| Diagnostic | prefill and decode GPU utilization, KV usage (mean, max), waiting requests (max), queue time (mean) | the same, without KV max |

Every value is the mean ± sample SD of per-run statistics across the three
repetitions; `(n=k)` and hollow markers mark fewer available runs, `n/a` an
unavailable value, and missing points break the line. Error bars are ±1 SD,
not confidence intervals (Student-t intervals stay in the retrospective's
`conditions.csv`). The x-axis is offered QPS on a log scale, labelled with the
load factor; a y-axis switches to log scale when values span more than 30×,
and says so. Figures are dependency-free SVG; convert them with any SVG tool
(for example `rsvg-convert -f pdf`) for LaTeX.

**WL1 at 2× load: TPOT variability.** The retrospective of job
`26607602.pbs101` reported CV 15.20% for TPOT P95 and 11.04% for TPOT P99
across the three repetitions. The cause has not been confirmed. Sampling noise
of tail percentiles over few requests, decode batch composition, transient
stalls, client or proxy streaming effects, and hardware state or run order
remain hypotheses (§11, TPOT investigation). `notes.md` restates the
per-repetition values and, when given the TPOT investigation output, its
exploratory SD/SE table. The B0–E1 comparison at this condition should state
this uncertainty; it is not a reason to rerun B0.
