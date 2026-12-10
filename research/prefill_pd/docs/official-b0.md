# Official B0 Benchmark (seed 0)

## 1. Objective and scope

This campaign measures compiled B0 (unmodified vLLM PD disaggregation) on
WL1 and WL2 at six load levels with three repetitions, for 36 runs in total.
Its outputs are the B0 reference numbers for later comparison with E1–E3.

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
3. in preflight, the traces, the client and generator code, and the datasets
   match their manifest checksums;
4. the ports and GPU UUIDs are correct, and the soft open-file limit is at
   least 4096. The runner raises the soft limit but never lowers it.

Each run is executed in a child process, as follows:

1. Check that the ports are free and the assigned GPUs are idle.
2. Start prefill and decode, wait for `/health`, then start the proxy and wait
   for `/healthcheck`.
3. Send the 128-token warm-up.
4. Copy the frozen trace and verify its SHA-256 again.
5. Capture metrics, start GPU sampling and run the benchmark.
6. Check that all three servers are still alive.
7. Capture metrics again, clean up, and confirm the GPUs are idle.
8. Write `FINISHED`.

On failure or SIGTERM, all server process groups are terminated, and the
attempt is marked `INCOMPLETE`.

### 4.1 Layout and attempts

```text
CAMPAIGN_ROOT/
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
- worker and proxy logs, `console.log` and `warmup.json`;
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
- both worker logs show `enforce_eager=False`.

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
- `{prefill,decode}_nixl_errors`: failed or expired NIXL transfers.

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
- NIXL transfers, bytes, transfer time, and failed or expired counts.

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

### 7.2 Verify and submit

On NSCC, after `git pull`:

```bash
cd $HOME/fyp/vllm-fyp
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
against CPU stub servers. See [tests/README.md](../tests/README.md).

## 9. Limitations

- Rates above 1x are intentionally overloaded and must be reported as such.
- For WL1, the trace-realized rate is 0.66–0.92 of the offered rate (§3.1).
- Repetitions measure run-to-run variability only; arrival order is fixed
  by seed 0.
- Compiled B0 is not a matched baseline for an eager E1 (§1).
- SIGTERM cleanup is immediate only during the benchmark, as described in
  [saturation.md](saturation.md) §7.
