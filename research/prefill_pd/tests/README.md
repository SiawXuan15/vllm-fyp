# Research infrastructure tests

`run_official_regression.py` exercises the official B0 benchmark
infrastructure end to end without GPUs. It copies the real
`run-b0-official.sh`, `b0-common.sh`, `analyze_official.py`,
`freeze_official_conditions.py` and benchmark client into a throw-away git
repository with small synthetic WL1/WL2 datasets and a synthetic saturation
summary. `serve-b0.sh` is replaced with `stub_pdd_server.py`, and `PATH`
stubs replace `nvidia-smi`, `setsid`, `timeout`, `sha256sum`, `uname`, `uv`
and `date --iso-8601`.

```bash
$WORKLOAD_PYTHON research/prefill_pd/tests/run_official_regression.py \
    --workdir NEW_EMPTY_DIR [--quick]
```

Requirements: bash, git, curl and perl; a workload Python with aiohttp,
numpy and regex; and free ports 8100, 8200 and 8192. The full run (36
campaign runs plus failure scenarios) takes about 10 minutes. `--quick` runs
3 conditions per repetition instead of 12.

Covered:

- **Trace integrity**
    - The freeze is deterministic and never overwrites.
    - `--verify` passes on the committed files and detects tampering.
    - Offered QPS is exactly `reference × factor`.
    - Run orders are permutations of the 12 conditions.
    - The manifest holds no commit hash.
- **Commit verification**
    - A wrong or abbreviated `EXPECTED_COMMIT` is refused.
    - A dirty tracked tree is refused.
    - A non-frozen B0 config, or an unknown condition or repetition, is
    refused.
    - A tampered trace or a modified client, even when committed, fails
    preflight.
    - No guard failure creates output.
- **Completeness**
    - All three repetitions run in the frozen order, one attempt per run.
    - Each attempt's trace is byte-identical to its frozen trace.
    - The campaign reports 36/36 complete, with conditions aggregated over 3
    repetitions.
    - Report outputs are never overwritten.
    - A report against another commit selects nothing.
- **Failure recovery**
    - A server crash makes the attempt invalid and `INCOMPLETE`.
    - A rerun skips valid runs and adds a new attempt without overwriting.
    - The first valid attempt is selected, not the best one.
    - SIGTERM mid-benchmark exits 143, kills every server and marks the
    attempt `INCOMPLETE`; a resubmission completes the run.
    - Proxy crash, eager-mode workers and busy GPUs are each detected.
- **Request failures**
    - An execution-valid run with failed requests is kept and not rerun.
    - Its completion rate, failure count and flags are reported.
    - Latency `n` equals the number of successful requests.
    - Throughput counts successes only.
    - Campaign-level request success is reported separately from
    completeness.
- **Post-hoc tampering**
    - Changes to the arrival trace, output tokens, request indices or the
    commit invalidate an attempt.

- **Campaign separation**
    - A root with the pre-fix name, an existing root without `campaign.json`,
    or a root of another campaign is refused by the runner and the report.
    - A changed `VLLM_HTTP_TIMEOUT_KEEP_ALIVE` is refused.
    - A proxy without the 2.0 s keep-alive makes the attempt invalid.
- **Failure attribution**
    - Decode-leg proxy transport errors are counted per leg, and the KV lease
    expiry is reported as potentially explained by them (count-based, not
    causal). Neither is reported as a NIXL failure.
    - A valid run with proxy transport errors stays execution-valid and is not
    rerun.
    - NIXL transfer failures are reported separately, and lease expiry without
    proxy errors is reported as unexplained.
    - Every stub server prints errors on SIGTERM. These count only as
    `shutdown_log_errors`, never as runtime errors; an injected crash does
    count as a runtime error.
- **Retrospective analysis** (`analysis/retrospective_official.py`)
    - It leaves every campaign file byte-identical and reports this itself.
    - Its per-run latency and dispatch QPS equal the official report.
    - Present zero-valued NIXL counters are reported as `zero`, not
    `missing`.
    - An existing or in-campaign output directory is refused.
    - The repetition screen ignores observation counts (`*_n`).
- **TPOT investigation** (`analysis/tpot_investigation.py`)
    - It leaves every campaign file unchanged; its per-run TPOT P95 equals
    the retrospective's; every condition has an SD and a request-level
    bootstrap SE.
- **B0 figures** (`analysis/b0_figures.py`)
    - It leaves the retrospective and the campaign unchanged; six valid SVG
    figures and one six-load table per workload and class; `notes.md`
    documents the WL1 2× TPOT variability as unconfirmed.

Unit tests:

```bash
# Proxy fix: keepalive_expiry=2.0 on both legs; all other client and pool
# settings identical to the upstream toy proxy; error lines; no retries.
.venv/bin/python -m unittest research/prefill_pd/tests/test_research_proxy.py
# Failure attribution and runtime/shutdown log windows.
$WORKLOAD_PYTHON -m unittest research/prefill_pd/tests/test_error_classification.py
# Retrospective: nvidia-smi -q/topo, NIXL missing vs zero, log windowing,
# Student-t CIs, missing values kept missing, approximate TTFT breakdown.
$WORKLOAD_PYTHON -m unittest research/prefill_pd/tests/test_retrospective_official.py
# TPOT investigation: histogram deltas and quantiles, decode concurrency,
# request, user-cluster and time-block bootstrap SE, rank correlation.
$WORKLOAD_PYTHON -m unittest research/prefill_pd/tests/test_tpot_investigation.py
# B0 figures: mean ± SD formatting, missing values, log scale, broken lines
# at gaps, hollow markers for reduced n, LaTeX escaping.
$WORKLOAD_PYTHON -m unittest research/prefill_pd/tests/test_b0_figures.py
```

`reproduce_keepalive_race.py` demonstrates the race and the fix. It is a
probabilistic demonstration, not a pass/fail test (docs/official-b0.md §10.1).

The stub servers exercise the control flow and validation logic only. They
say nothing about vLLM performance.
