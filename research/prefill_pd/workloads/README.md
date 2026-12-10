# PrefillOnly Experimental Workloads

## Overview

This directory contains the experimental workload and benchmarking infrastructure for evaluating Hybrid Prefilling and JCT-aware Scheduling in vLLM Prefill-Decode Disaggregation (PDD).

The workloads are adapted from the original PrefillOnly experimental artifact.

## References

- Paper: <https://arxiv.org/abs/2505.07203>
- Official artifact: <https://zenodo.org/records/16972909>

## Workload Configuration

| Parameter | WL1 | WL2 |
| --- | ---: | ---: |
| Users | 20 | 60 |
| Requests per user | 50 | 1 |
| Total requests | 1000 | 60 |
| Mean profile length | 14000 | 40000 |
| Profile standard deviation | 3000 | 10000 |
| Minimum profile length | 11000 | 10000 |
| Maximum profile length | 17000 | 60000 |
| Mean document length | 150 | 2 |
| Random seed | 0 | 0 |
| Primary output length | 16 | 16 |

The WL2 configuration follows the released experimental artifact, which differs from the workload description in the paper.

## Experimental Adaptations

- Target model: Llama-3.1-8B.
- Architecture: Prefill-Decode Disaggregation.
- Proposed maximum context length: 65536 tokens.
- Output length increased from 1 to 16 tokens (primary) to enable TPOT evaluation; 128 tokens is retained for secondary sensitivity experiments.
- User arrival timestamps are generated offline and replayed asynchronously.
- Saturation calibration uses `--all-at-once`: every expected arrival is 0, in seeded user-grouped order.
- The same datasets and arrival schedules are used across experimental configurations.
- TTFT is the primary performance metric, while TPOT is monitored for degradation.

## Reproducibility

Datasets are generated using fixed parameters and random seeds.

SHA-256 checksums are recorded in `dataset_checksums.sha256` to verify that regenerated datasets are identical.

Generated datasets and benchmark outputs are excluded from Git.

## Components

| File | Purpose |
| --- | --- |
| `generate_dataset_linkedin.py` | Adapted PrefillOnly dataset generator |
| `generate_wl1.sh` | Generate WL1 |
| `generate_wl2.sh` | Generate WL2 |
| `validate_dataset.py` | Validate token lengths and dataset structure |
| `request_arrivals.py` | Generate reproducible timed (`--qps`) or all-at-once (`--all-at-once`) arrival schedules |
| `freeze_official_conditions.py` | Freeze the official B0 traces and manifest from the saturation summary (`--verify` to check) |
| `async_replay.py` | Test asynchronous request timing |
| `benchmark_pdd.py` | Execute HTTP benchmarks against PDD |
| `mock_server.py` | Test benchmark functionality locally |
| `requirements.txt` | Record local Python dependencies |
| `dataset_checksums.sha256` | Verify dataset integrity |

## Validation Status

Local tests cover dataset generation, tokenization, asynchronous request submission, streaming response parsing, latency measurement and incomplete response detection.

Actual PDD streaming compatibility, GPU memory feasibility and performance remain to be validated on NSCC.
