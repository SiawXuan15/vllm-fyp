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

The stub servers exercise the control flow and validation logic only. They
say nothing about vLLM performance.
