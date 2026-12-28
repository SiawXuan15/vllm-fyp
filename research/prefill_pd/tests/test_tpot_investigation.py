# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the TPOT investigation helpers (no campaign needed).

Run: $WORKLOAD_PYTHON -B -m unittest test_tpot_investigation (from tests/).
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import tpot_investigation as ti  # noqa: E402

NAME = "vllm:inter_token_latency_seconds"


def prom(buckets, total, count):
    lines = [
        f'{NAME}_bucket{{engine="0",le="{le}",model_name="m"}} {c}' for le, c in buckets
    ]
    lines += [
        f'{NAME}_sum{{engine="0",model_name="m"}} {total}',
        f'{NAME}_count{{engine="0",model_name="m"}} {count}',
    ]
    return "\n".join(lines) + "\n"


class Histograms(unittest.TestCase):
    def snapshots(self):
        before = prom([("0.01", 5), ("0.02", 5), ("0.05", 5), ("+Inf", 5)], 0.03, 5)
        after = prom(
            [("0.01", 5), ("0.02", 85), ("0.05", 103), ("+Inf", 105)], 2.43, 105
        )
        with tempfile.TemporaryDirectory() as tmp:
            b, a = Path(tmp, "b"), Path(tmp, "a")
            b.write_text(before)
            a.write_text(after)
            return ti.metrics(b), ti.metrics(a)

    def test_delta_and_quantiles(self):
        h = ti.histogram(*self.snapshots(), NAME)
        self.assertEqual(h["count"], 100)
        self.assertAlmostEqual(h["sum"], 2.4)
        self.assertEqual(h["buckets"][-1], (float("inf"), 100))
        # 80 of 100 fall in (0.01, 0.02]: the median interpolates to 0.01625.
        self.assertAlmostEqual(ti.hist_quantile(h, 0.5), 0.01625)
        # P99 lies in (0.02, 0.05] (cumulative 80 -> 98), then +Inf.
        self.assertEqual(ti.hist_quantile(h, 0.99), 0.05)
        s = ti.hist_summary(h, 1000)
        self.assertAlmostEqual(s["mean"], 24.0)
        self.assertAlmostEqual(s["fraction_above"]["20"], 0.2)
        self.assertIn("bucket", s["note"])

    def test_missing_histogram_is_none_not_zero(self):
        before, after = self.snapshots()
        self.assertIsNone(ti.histogram(before, after, "vllm:absent"))
        self.assertIsNone(ti.hist_summary(None))
        self.assertIsNone(ti.hist_quantile(None, 0.5))

    def test_counter_reset_is_rejected(self):
        before, after = self.snapshots()
        self.assertIsNone(ti.histogram(after, before, NAME))

    def test_server_side_without_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = ti.server_side(Path(tmp), "decode")
        self.assertEqual(set(out), set(ti.SERVER_HISTOGRAMS))
        self.assertTrue(all(v is None for v in out.values()))


class Concurrency(unittest.TestCase):
    def test_per_request_overlap_includes_itself(self):
        start = np.array([0.0, 0.0, 2.0])
        end = np.array([2.0, 1.0, 4.0])
        c = ti.concurrency_per_request(start, end)
        # Request 0: itself for 2 s plus request 1 for 1 s -> 1.5.
        self.assertAlmostEqual(c[0], 1.5)
        self.assertAlmostEqual(c[1], 2.0)
        self.assertAlmostEqual(c[2], 1.0)

    def test_time_weighted_profile(self):
        p = ti.concurrency_profile(np.array([0.0, 0.0, 2.0]), np.array([2.0, 1.0, 4.0]))
        # 2 for 1 s, 1 for 1 s, 1 for 2 s -> 5/4.
        self.assertAlmostEqual(p["time_weighted_mean"], 1.25)
        self.assertEqual(p["max"], 2.0)

    def test_empty(self):
        self.assertEqual(ti.concurrency_per_request(np.array([]), np.array([])).size, 0)
        self.assertIsNone(ti.concurrency_profile(np.array([]), np.array([]))["max"])


class Statistics(unittest.TestCase):
    def test_bootstrap_is_deterministic_and_reflects_tail_noise(self):
        rng = np.random.default_rng(1)
        v = rng.lognormal(0, 0.5, 1000)
        a, b = ti.bootstrap_se(v, 500, 0), ti.bootstrap_se(v, 500, 0)
        self.assertEqual(a, b)
        self.assertGreater(a["p99"], a["mean"])
        self.assertEqual(ti.bootstrap_se([1.0], 500, 0), dict.fromkeys(ti.STATS))

    def test_cluster_bootstrap_keeps_within_cluster_correlation(self):
        # 20 clusters of 50 identical values: only 20 independent units.
        rng = np.random.default_rng(2)
        levels = rng.normal(10, 1, 20)
        v = np.repeat(levels, 50)
        groups = np.repeat(np.arange(20), 50)
        iid = ti.bootstrap_se(v, 400, 0)
        cluster = ti.bootstrap_se(v, 400, 0, groups)
        # Ignoring the clusters understates the SE of the mean ~sqrt(50)-fold.
        self.assertGreater(cluster["mean"], 4 * iid["mean"])

    def test_too_few_clusters_is_unavailable(self):
        v = np.arange(100.0)
        se = ti.bootstrap_se(v, 100, 0, np.arange(100) % (ti.MIN_GROUPS - 1))
        self.assertEqual(se, dict.fromkeys(ti.STATS))

    def test_variants_report_schemes_and_group_counts(self):
        ok = [{"user_id": f"u{i % 12}", "actual_arrival": i * 0.1} for i in range(240)]
        tpot = np.linspace(1, 2, 240)
        se, groups = ti.bootstrap_variants(ok, tpot, 100, 0, 2.0)
        self.assertEqual(set(se), set(ti.BOOTSTRAPS))
        self.assertEqual(groups, {"users": 12, "time_blocks": 12, "block_s": 2.0})
        self.assertTrue(all(se[b]["p95"] is not None for b in ti.BOOTSTRAPS))
        no_users = [{"actual_arrival": r["actual_arrival"]} for r in ok]
        se, _ = ti.bootstrap_variants(no_users, tpot, 100, 0, 2.0)
        self.assertIsNone(se["user_cluster"]["mean"])

    def test_summary_of_nothing_is_unavailable(self):
        s = ti.summary([])
        self.assertEqual(s["n"], 0)
        self.assertIsNone(s["p99"])

    def test_spearman_handles_ties_and_constant_input(self):
        r = ti.correlation([1, 2, 2, 3], [10, 20, 20, 30])
        self.assertAlmostEqual(r["spearman"], 1.0)
        self.assertIsNone(ti.correlation([1, 1, 1], [1, 2, 3])["spearman"])
        self.assertEqual(ti.correlation([1, np.nan, 3, 4], [1, 2, 3, 5])["n"], 3)

    def test_sd_ratio_bounds_match_chi_square_two_df(self):
        # chi2 with 2 df has quantile -2 ln(1 - p).
        lo = (-2 * np.log(0.975) / 2) ** 0.5
        hi = (-2 * np.log(0.025) / 2) ** 0.5
        self.assertAlmostEqual(ti.SD_RATIO_95[0], lo, places=2)
        self.assertAlmostEqual(ti.SD_RATIO_95[1], hi, places=2)


if __name__ == "__main__":
    unittest.main()
