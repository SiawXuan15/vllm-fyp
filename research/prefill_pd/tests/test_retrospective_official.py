# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for analysis/retrospective_official.py parsers and statistics.

Run: python -m unittest research/prefill_pd/tests/test_retrospective_official.py
"""

import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import retrospective_official as ro  # noqa: E402

SMI_Q = """
==============NVSMI LOG==============

Timestamp                                 : Thu Dec 10 14:00:00 2026
Driver Version                            : 550.54.15
CUDA Version                              : 12.4

Attached GPUs                             : 2
GPU 00000000:07:00.0
    Product Name                          : NVIDIA A100-SXM4-40GB
    Product Architecture                  : Ampere
    Persistence Mode                      : Enabled
    MIG Mode
        Current                           : Disabled
        Pending                           : Disabled
    GPU UUID                              : GPU-aaaa
    VBIOS Version                         : 92.00.36.00.02
    FB Memory Usage
        Total                             : 40960 MiB
    Clocks
        SM                                : 210 MHz
    Max Clocks
        SM                                : 1410 MHz
GPU 00000000:0F:00.0
    Product Name                          : NVIDIA A100-SXM4-40GB
    Product Architecture                  : Ampere
    GPU UUID                              : GPU-bbbb
"""
TOPO = (
    "\tGPU0\tGPU1\tGPU2\tNIC0\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\n"
    "GPU0\t X \tNV12\tSYS\tSYS\t0-15\t0\t\tN/A\n"
    "GPU1\tNV12\t X \tSYS\tSYS\t0-15\t0\t\tN/A\n"
    "GPU2\tSYS\tSYS\t X \tPHB\t16-31\t1\t\tN/A\n"
)
INVENTORY = (
    "index, uuid, name, pci.bus_id, driver_version, memory.total [MiB]\n"
    "0, GPU-aaaa, A100, 00000000:07:00.0, 550.54.15, 40960 MiB\n"
    "2, GPU-bbbb, A100, 00000000:0F:00.0, 550.54.15, 40960 MiB\n"
)


def stats_line(ts, running, waiting, kv):
    return (
        f"(APIServer pid=1) INFO 12-10 {ts} [loggers.py:250] Engine 000: "
        "Avg prompt throughput: 900.0 tokens/s, Avg generation throughput: "
        f"20.0 tokens/s, Running: {running} reqs, Waiting: {waiting} reqs, "
        f"GPU KV cache usage: {kv}%, Prefix cache hit rate: 40.0%"
    )


class EnvironmentParsing(unittest.TestCase):
    def test_smi_fields_are_attributed_to_the_right_gpu(self):
        top, gpus = ro.parse_smi_q(SMI_Q)
        self.assertEqual(ro.pick(top, "Driver Version"), "550.54.15")
        gpu = gpus["00000000:07:00.0"]
        self.assertEqual(ro.pick(gpu, "Max Clocks/SM"), "1410 MHz")
        self.assertEqual(ro.pick(gpu, "MIG Mode/Current"), "Disabled")
        self.assertEqual(ro.pick(gpus["00000000:0F:00.0"], "GPU UUID"), "GPU-bbbb")

    def test_gpu_identity_and_link_use_assigned_uuids(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            (job / "gpu-info.txt").write_text(SMI_Q)
            (job / "gpu-topology.txt").write_text(TOPO)
            (job / "gpu-inventory.csv").write_text(INVENTORY)
            ident = ro.gpu_identity(job, "GPU-aaaa")
            self.assertEqual(ident["architecture"], "Ampere")
            self.assertEqual(ident["cuda"], "12.4")
            # Indices come from the inventory, not the PBS order: 0 and 2.
            self.assertEqual(ro.gpu_link(job, "GPU-aaaa", "GPU-bbbb"), "SYS")
            self.assertIsNone(ro.gpu_link(job, "GPU-aaaa", "GPU-missing"))

    def test_consistency_separates_expected_variation(self):
        rows = ro.consistency(
            {
                "rep1": {"hostname": "a", "vllm_version": "1", "d": {"x": 1}},
                "rep2": {"hostname": "b", "vllm_version": "2", "d": {"x": 1}},
            }
        )
        by = {r["field"]: r for r in rows}
        self.assertTrue(by["hostname"]["expected_to_vary"])
        self.assertFalse(by["vllm_version"]["consistent"])
        self.assertTrue(by["d.x"]["consistent"])

    def test_git_status_distinguishes_clean_dirty_and_missing(self):
        # An empty `git status --porcelain` file is a clean tree.
        self.assertIs(ro.git_clean(""), True)
        self.assertIs(ro.git_clean("\n"), True)
        self.assertIs(ro.git_clean(" M vllm/x.py\n"), False)
        self.assertIsNone(ro.git_clean(None))

    def test_job_environment_reads_git_status_and_checksums(self):
        with tempfile.TemporaryDirectory() as tmp:
            job = Path(tmp)
            env = ro.job_environment(job, False)
            self.assertIsNone(env["git_status_clean"])
            self.assertIsNone(env["datasets_ok"])
            (job / "git-status.txt").write_text("")
            (job / "dataset-checksums.txt").write_text("a.jsonl: OK\n")
            env = ro.job_environment(job, False)
            self.assertIs(env["git_status_clean"], True)
            self.assertIs(env["datasets_ok"], True)
            (job / "git-status.txt").write_text(" M x\n")
            (job / "dataset-checksums.txt").write_text("a.jsonl: FAILED\n")
            env = ro.job_environment(job, False)
            self.assertIs(env["git_status_clean"], False)
            self.assertIs(env["datasets_ok"], False)


class NixlStatus(unittest.TestCase):
    """Missing metrics must never be reported as zero."""

    def test_status(self):
        key = ("vllm:nixl_num_failed_transfers_total", 'engine="0"')
        self.assertEqual(
            ro.series_status({key: 0.0}, {key: 0.0}, "nixl_num_failed_transfers_total"),
            ("zero", 0.0),
        )
        self.assertEqual(
            ro.series_status({key: 1.0}, {key: 3.0}, "nixl_num_failed_transfers_total"),
            ("nonzero", 2.0),
        )
        self.assertEqual(
            ro.series_status({}, {}, "nixl_num_failed_transfers_total"),
            ("missing", None),
        )
        self.assertEqual(
            ro.series_status({key: 0.0}, {}, "nixl_num_failed_transfers_total"),
            ("missing_after", None),
        )
        self.assertEqual(
            ro.series_status({key: 5.0}, {key: 1.0}, "nixl_num_failed_transfers_total"),
            ("counter_reset", None),
        )


class SchedulerSamples(unittest.TestCase):
    def test_only_benchmark_window_lines_are_used(self):
        started = datetime.fromisoformat("2026-12-10T14:00:00+08:00")
        start = started.timestamp() + 100
        runtime = "\n".join(
            [
                stats_line("14:00:50", 1, 0, 1.0),  # warm-up, before the window
                stats_line("14:01:50", 8, 3, 40.0),
                stats_line("14:02:10", 2, 0, 10.0),
                stats_line("14:03:30", 9, 9, 99.0),  # after end + interval
            ]
        )
        rows, window = ro.scheduler_samples(runtime, start, start + 20, started)
        self.assertEqual(window, "benchmark-window")
        self.assertEqual([r["waiting"] for r in rows], [3.0, 0.0])

    def test_untimed_logs_fall_back_to_whole_runtime(self):
        line = stats_line("x", 1, 0, 1.0).replace("INFO 12-10 x ", "")
        rows, window = ro.scheduler_samples(line, 0.0, 1.0, datetime.now())
        self.assertEqual((len(rows), window), (1, "whole-runtime"))


class Timing(unittest.TestCase):
    def test_arrival_error_and_rates(self):
        results = [
            {
                "request_index": i,
                "expected_arrival": i * 0.5,
                "actual_arrival": i * 0.5 + 0.002 * i,
                "request_sent": i * 0.5 + 0.002 * i + 0.001,
                "success": True,
            }
            for i in range(11)
        ]
        cond = {"offered_qps": 2.0}
        t = ro.arrival_timing(results, cond)
        self.assertAlmostEqual(t["arrival_error_s"]["max"], 0.02)
        self.assertAlmostEqual(t["send_lag_s"]["mean"], 0.001)
        self.assertAlmostEqual(t["trace_qps"], 2.0)
        self.assertAlmostEqual(t["dispatch_qps"], 10 / 5.02)
        self.assertEqual(t["late_gt_0.01s"], 5)
        self.assertEqual(t["order_inversions"], 0)
        self.assertFalse(t["client_limited"])

    def test_missing_send_times_leave_client_limited_unknown(self):
        results = [
            {"request_index": i, "expected_arrival": i * 0.5, "actual_arrival": i * 0.5}
            for i in range(5)
        ]
        t = ro.arrival_timing(results, {"offered_qps": 2.0})
        self.assertEqual(t["send_lag_s"]["n"], 0)
        self.assertIsNone(t["send_lag_s"]["p99"])
        self.assertIsNone(t["client_limited"])
        self.assertIsNone(ro.SUMMARY_METRICS["send_lag_p99_ms"]({"timing": t}))


class ConfidenceIntervals(unittest.TestCase):
    def test_n3_uses_student_t_with_two_degrees_of_freedom(self):
        s = ro.across([1.0, 2.0, 3.0])
        self.assertAlmostEqual(s["sd"], 1.0)
        self.assertAlmostEqual(s["cv"], 0.5)
        self.assertAlmostEqual(s["t_crit"], 4.302652730)
        self.assertAlmostEqual(s["ci95_half"], 4.302652730 / 3**0.5)
        self.assertAlmostEqual(s["ci95_low"], 2.0 - s["ci95_half"])
        self.assertEqual((s["n"], s["n_missing"]), (3, 0))
        self.assertEqual(ro.pm(s, 3), "2.000 ± 1.000")

    def test_table_matches_reference_values_and_never_uses_z(self):
        # t(0.975, df) reference values (e.g. NIST/SEMATECH t table).
        for df, t in ((1, 12.706), (2, 4.303), (8, 2.306), (10, 2.228), (30, 2.042)):
            self.assertAlmostEqual(ro.t975(df), t, places=3)
        self.assertEqual(sorted(ro.T975), list(range(1, 31)))
        self.assertIsNone(ro.t975(31))
        s = ro.across([float(x) for x in range(32)])
        self.assertIsNone(s["ci95_half"])
        self.assertIn("not tabulated", s["ci95_note"])

    def test_missing_values_are_counted_not_zeroed(self):
        s = ro.across([10.0, None, 14.0])
        self.assertEqual((s["n"], s["n_missing"]), (2, 1))
        self.assertAlmostEqual(s["mean"], 12.0)
        self.assertAlmostEqual(s["t_crit"], 12.706204736)
        self.assertEqual(ro.pm(s, 3), "12.00 ± 2.83 (n=2)")
        none = ro.across([None, None, None])
        self.assertEqual((none["n"], none["mean"], none["ci95_half"]), (0, None, None))
        self.assertEqual(ro.pm(none, 3), "n/a (n=0)")
        self.assertEqual(ro.ci_text(none), "n/a")


def worker(**values):
    w = dict.fromkeys([f"{h}_mean_s" for h in ro.HISTOGRAMS])
    w.update(values)
    return w


def breakdown_run(client, prefill, decode, n=10, counts=(10, 10)):
    prefill["histogram_counts"] = {"e2e_request_latency_seconds": counts[0]}
    decode["histogram_counts"] = {"time_to_first_token_seconds": counts[1]}
    return {
        "latency_ms": {"ttft": {"mean": client, "n": n}},
        "workers": {"prefill": prefill, "decode": decode},
    }


class Breakdown(unittest.TestCase):
    def test_measured_and_derived_are_separate_and_shares_close(self):
        run = breakdown_run(
            400.0,
            worker(
                e2e_request_latency_seconds_mean_s=0.30,
                request_queue_time_seconds_mean_s=0.10,
                request_prefill_time_seconds_mean_s=0.19,
            ),
            worker(time_to_first_token_seconds_mean_s=0.05),
        )
        b = ro.ttft_breakdown(run)
        self.assertNotIn("proxy_and_client", str(b))
        self.assertAlmostEqual(b["measured_ms"]["prefill_e2e"], 300.0)
        self.assertAlmostEqual(b["derived_ms"]["unattributed_residual"], 50.0)
        self.assertAlmostEqual(b["derived_ms"]["prefill_other"], 10.0)
        self.assertTrue(b["complete"])
        self.assertAlmostEqual(sum(b["share"].values()), 1.0)
        self.assertEqual(b["largest_component"], "prefill_compute")
        self.assertEqual(b["inconsistencies"], [])
        self.assertIn("approximate", b["kind"])

    def test_negative_residual_is_kept_and_flagged(self):
        run = breakdown_run(
            300.0,
            worker(
                e2e_request_latency_seconds_mean_s=0.30,
                request_queue_time_seconds_mean_s=0.10,
                request_prefill_time_seconds_mean_s=0.25,
            ),
            worker(time_to_first_token_seconds_mean_s=0.05),
            counts=(12, 10),
        )
        b = ro.ttft_breakdown(run)
        self.assertAlmostEqual(b["derived_ms"]["unattributed_residual"], -50.0)
        self.assertIn("negative_residual", b["inconsistencies"])
        self.assertIn("prefill_queue_plus_compute_exceeds_e2e", b["inconsistencies"])
        self.assertIn("request_populations_differ", b["inconsistencies"])

    def test_blocking_inconsistency_suppresses_largest_component(self):
        # Complete, but the request populations differ: no attribution.
        run = breakdown_run(
            400.0,
            worker(
                e2e_request_latency_seconds_mean_s=0.30,
                request_queue_time_seconds_mean_s=0.10,
                request_prefill_time_seconds_mean_s=0.19,
            ),
            worker(time_to_first_token_seconds_mean_s=0.05),
            counts=(12, 10),
        )
        b = ro.ttft_breakdown(run)
        self.assertTrue(b["complete"])
        self.assertEqual(b["inconsistencies"], ["request_populations_differ"])
        self.assertFalse(b["usable_for_attribution"])
        self.assertIsNone(b["largest_component"])

    def test_non_blocking_inconsistency_keeps_largest_component(self):
        run = breakdown_run(
            400.0,
            worker(
                e2e_request_latency_seconds_mean_s=0.10,
                request_queue_time_seconds_mean_s=0.02,
                request_prefill_time_seconds_mean_s=0.07,
            ),
            worker(time_to_first_token_seconds_mean_s=0.05),
        )
        b = ro.ttft_breakdown(run)
        self.assertEqual(b["inconsistencies"], ["residual_exceeds_half_of_client_ttft"])
        self.assertTrue(b["usable_for_attribution"])
        self.assertEqual(b["largest_component"], "unattributed_residual")

    def test_missing_measurements_make_it_incomplete(self):
        run = breakdown_run(
            400.0,
            worker(e2e_request_latency_seconds_mean_s=0.30),
            worker(time_to_first_token_seconds_mean_s=0.05),
        )
        b = ro.ttft_breakdown(run)
        self.assertFalse(b["complete"])
        self.assertIsNone(b["largest_component"])
        self.assertIn("prefill_queue", b["missing_measurements"])
        self.assertFalse(
            ro.ttft_breakdown({**run, "latency_ms": {"ttft": {"mean": None, "n": 0}}})[
                "available"
            ]
        )


def bottleneck_run(**over):
    w = {
        "gpu_util_mean_pct": 50.0,
        "waiting_max": 0.0,
        "samples_at_seq_limit": 0,
        "kv_usage_max_pct": 10.0,
        "preemptions": 0.0,
    }
    run = {
        "throughput_over_dispatch": 1.0,
        "completion": {"ttft_growth": 1.0, "drain_s": 0.1},
        "timing": {"client_limited": False},
        "workers": {"prefill": dict(w), "decode": dict(w)},
        "ttft_breakdown": {
            "complete": True,
            "usable_for_attribution": True,
            "share": {
                "prefill_queue": 0.1,
                "prefill_compute": 0.7,
                "prefill_other": 0.0,
                "decode_first_token": 0.1,
                "unattributed_residual": 0.1,
            },
        },
    }
    for key, value in over.items():
        if key == "preemptions":
            run["workers"]["decode"]["preemptions"] = value
        elif key == "client_limited":
            run["timing"]["client_limited"] = value
        else:
            run[key] = value
    return run


class SummaryMetrics(unittest.TestCase):
    def test_every_latency_has_mean_and_percentiles(self):
        for m in ("ttft", "tpot", "jct"):
            for stat in ("mean", "p50", "p95", "p99"):
                self.assertIn(f"{m}_{stat}_ms", ro.SUMMARY_METRICS)
        run = {
            "latency_ms": {
                m: {"mean": 1.0, "p50": 2.0, "p95": 3.0, "p99": 4.0}
                for m in ("ttft", "tpot", "jct")
            }
        }
        self.assertEqual(ro.SUMMARY_METRICS["tpot_p95_ms"](run), 3.0)
        self.assertEqual(ro.SUMMARY_METRICS["jct_p95_ms"](run), 3.0)

    def test_main_table_has_value_and_ci_for_every_latency_statistic(self):
        stat = ro.across([10.0, 11.0, 12.0])
        cond = {
            "workload": "wl1",
            "load_label": "x1",
            "offered_qps": 1.0,
            "trace_realized_qps": 1.0,
            "repetitions": ["rep1", "rep2", "rep3"],
            "runs_valid": 3,
            "runs_expected": 3,
            "data_status": "complete",
            "completion_rate": 1.0,
        } | {name: stat for name in ro.SUMMARY_METRICS}
        row = ro.main_table([cond])[0]
        for m in ("TTFT", "TPOT", "JCT"):
            for s in ("mean", "P50", "P95", "P99"):
                self.assertIn("±", row[f"{m} {s} (ms)"])
                self.assertIn("[", row[f"{m} {s} 95% CI"])
        self.assertEqual(row["n (runs)"], 3)


class NoValidRuns(unittest.TestCase):
    """A condition without any valid run (incomplete campaign)."""

    def setUp(self):
        manifest = {
            "repetitions": ["rep1", "rep2", "rep3"],
            "conditions": [
                {
                    "id": "wl1-x1-seed0",
                    "workload": "wl1",
                    "load_label": "x1",
                    "load_factor": 1,
                    "offered_qps": 1.0,
                    "trace_realized_qps": 1.0,
                    "requests": 10,
                }
            ],
        }
        self.conditions, _ = ro.condition_tables([], {}, manifest, 0.10)
        self.c = self.conditions[0]

    def test_statistics_are_unavailable_not_zero(self):
        self.assertEqual(self.c["runs_valid"], 0)
        self.assertEqual(self.c["data_status"], "no valid runs")
        self.assertIsNone(self.c["completion_rate"])
        for name in ro.SUMMARY_METRICS:
            self.assertEqual(self.c[name]["n"], 0)
            self.assertIsNone(self.c[name]["mean"])
        b = self.c["bottleneck"]
        self.assertIn("no valid runs", b["label"])
        self.assertEqual(b["missing_evidence"][0], "runs")
        self.assertTrue(all(v is None for v in b["criteria"].values()))
        self.assertIsNone(b["evidence"]["throughput_over_dispatch"]["mean"])

    def test_tables_export_without_error(self):
        row = ro.breakdown_rows(self.conditions, [])[0]
        self.assertEqual(row["runs"], 0)
        self.assertIn("no valid runs", row["bottleneck_indication"])
        table = ro.main_table(self.conditions)[0]
        self.assertEqual(table["TTFT P95 (ms)"], "n/a (n=0)")
        self.assertEqual(table["Data status"], "no valid runs")
        self.assertEqual(ro.condition_rows(self.conditions)[0]["runs_valid"], 0)

    def test_partial_condition_is_marked_incomplete(self):
        self.assertEqual(ro.data_status(2, 3), "incomplete (2/3 runs)")
        self.assertEqual(ro.data_status(3, 3), "complete")


class RepetitionEffects(unittest.TestCase):
    def runs(self, values):
        return [
            {
                "condition": "c",
                "repetition": rep,
                "latency_ms": {
                    m: {"mean": v, "p50": v, "p95": v, "p99": v}
                    for m in ("ttft", "tpot", "jct")
                },
                "achieved_throughput_req_s": v,
            }
            for rep, v in values
        ]

    def effects(self, values):
        runs = self.runs(values)
        cond = {"condition": "c"} | {
            name: ro.across([ro.SUMMARY_METRICS[name](r) for r in runs])
            for name in ro.REP_EFFECT_METRICS
        }
        return ro.repetition_effects(runs, [cond])

    def test_observation_counts_are_not_deviations(self):
        # Within 1% of the mean, with 12 observations per metric.
        rows = self.effects(
            [(f"rep{i % 3 + 1}", 100.0 + (i % 3 - 1)) for i in range(36)]
        )
        for row in rows:
            self.assertEqual(row["ttft_mean_ms_n"], 12)
            self.assertEqual(ro.systematic_deviations(row), {})

    def test_real_deviation_is_reported(self):
        rows = self.effects([("rep1", 90.0), ("rep2", 100.0), ("rep3", 110.0)])
        devs = ro.systematic_deviations(rows[0])
        self.assertIn("tpot_p99_ms_mean_rel_dev", devs)
        self.assertTrue(all(k.endswith("_mean_rel_dev") for k in devs))
        self.assertEqual(ro.systematic_deviations(rows[1]), {})

    def test_tpot_is_included(self):
        self.assertIn("tpot_mean_ms", ro.REP_EFFECT_METRICS)
        self.assertIn("tpot_p99_ms", ro.REP_EFFECT_METRICS)


class MetricClasses(unittest.TestCase):
    def test_classes(self):
        for name in ("ttft_p99_ms", "tpot_p95_ms", "tpot_mean_ms"):
            self.assertEqual(ro.metric_class(name), "primary")
        for name in ("jct_mean_ms", "throughput_req_s", "output_tok_s"):
            self.assertEqual(ro.metric_class(name), "secondary")
        self.assertEqual(ro.metric_class("dispatch_qps"), "load validation")
        self.assertEqual(ro.metric_class("decode_kv_usage_max_pct"), "diagnostic")

    def test_primary_columns_come_first(self):
        stat = ro.across([10.0, 11.0, 12.0])
        cond = {
            "workload": "wl1",
            "load_label": "x1",
            "offered_qps": 1.0,
            "trace_realized_qps": 1.0,
            "repetitions": ["rep1", "rep2", "rep3"],
            "runs_valid": 3,
            "runs_expected": 3,
            "data_status": "complete",
            "completion_rate": 1.0,
        } | {name: stat for name in ro.SUMMARY_METRICS}
        table = ro.main_table([cond])
        cols = list(table[0])
        first_jct = cols.index("JCT mean (ms)")
        self.assertTrue(
            all(cols.index(c) < first_jct for c in cols if c.startswith("TPOT"))
        )
        primary = list(ro.table_subset(table, ("TTFT", "TPOT"))[0])
        self.assertFalse(any(c.startswith(("JCT", "Throughput")) for c in primary))
        self.assertEqual(primary[-1], "Data status")


class Bottleneck(unittest.TestCase):
    def test_complete_evidence_gives_hedged_label(self):
        b = ro.bottleneck([bottleneck_run() for _ in range(3)], {})
        self.assertEqual(b["missing_evidence"], [])
        self.assertIn("approximate", b["label"])
        self.assertIn("not a causal finding", b["status"])

    def test_missing_evidence_is_not_absence_of_a_problem(self):
        runs = [bottleneck_run(), bottleneck_run(preemptions=None), bottleneck_run()]
        b = ro.bottleneck(runs, {})
        self.assertIsNone(b["criteria"]["preemptions"])
        self.assertIn("insufficient data", b["label"])
        self.assertIn("preemptions", b["missing_evidence"])
        runs = [bottleneck_run(throughput_over_dispatch=None, completion={})] * 3
        self.assertIsNone(ro.bottleneck(runs, {})["overloaded"])
        runs = [bottleneck_run(client_limited=None)] * 3
        self.assertIn("client_limited", ro.bottleneck(runs, {})["missing_evidence"])

    def test_inconsistent_breakdowns_do_not_name_a_component(self):
        bad = bottleneck_run()
        bad["ttft_breakdown"] = {
            **bad["ttft_breakdown"],
            "inconsistencies": ["negative_residual"],
            "usable_for_attribution": False,
        }
        b = ro.bottleneck([bottleneck_run(), bottleneck_run(), bad], {})
        self.assertEqual(b["evidence"]["ttft_breakdown_usable_runs"], 2)
        self.assertIn("(breakdown from 2/3 runs)", b["label"])
        b = ro.bottleneck([bad] * 3, {})
        self.assertIn("ttft_breakdown", b["missing_evidence"])
        self.assertIn("insufficient data", b["label"])

    def test_positive_finding_survives_other_missing_evidence(self):
        runs = [bottleneck_run(preemptions=3.0), bottleneck_run(client_limited=None)]
        self.assertIn("preemptions observed", ro.bottleneck(runs, {})["label"])


if __name__ == "__main__":
    unittest.main()
