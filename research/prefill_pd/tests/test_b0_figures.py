# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the B0 publication tables and figures (no campaign needed).

Run: $WORKLOAD_PYTHON -B -m unittest test_b0_figures (from tests/).
"""

import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))

import b0_figures as bf  # noqa: E402

SVG = "{http://www.w3.org/2000/svg}"


def stat(mean, sd, n=3):
    return {"mean": mean, "sd": sd, "n": n, "cv": None, "values": []}


def conditions(ttft=(40, 45, 70, 900, 8000, 21000), missing_p99_at=None):
    out = []
    for k, (lf, q) in enumerate(
        [(0.25, 5.87), (0.5, 11.7), (1, 23.5), (2, 47.0), (3, 70.5), (4, 94.0)]
    ):
        c = {
            "workload": "wl1",
            "load_label": f"{lf:g}x",
            "load_factor": lf,
            "offered_qps": q,
            "runs_valid": 3,
            "runs_expected": 3,
        }
        c["ttft_mean_ms"] = stat(ttft[k], ttft[k] * 0.1)
        c["ttft_p95_ms"] = stat(ttft[k] * 2, ttft[k] * 0.2)
        c["ttft_p99_ms"] = (
            stat(None, None, 0) if lf == missing_p99_at else stat(ttft[k] * 3, 1.0)
        )
        for m in ("tpot_mean_ms", "tpot_p95_ms", "tpot_p99_ms"):
            c[m] = stat(12.0 + lf, 0.3, 2 if lf == 2 else 3)
        out.append(c)
    return out


class Formatting(unittest.TestCase):
    def test_mean_and_sd_share_precision(self):
        p = {"mean": 1.3312, "sd": 0.000574, "n": 3, "expected": 3}
        self.assertEqual(bf.pm(p), "1.33 ± <0.01")
        p = {"mean": 123.456, "sd": 5.67, "n": 3, "expected": 3}
        self.assertEqual(bf.pm(p), "123 ± 6")

    def test_missing_and_reduced_n_are_marked(self):
        self.assertEqual(
            bf.pm({"mean": None, "sd": None, "n": 0, "expected": 3}), "n/a"
        )
        self.assertEqual(
            bf.pm({"mean": 2.0, "sd": None, "n": 1, "expected": 3}), "2.00 ± n/a (n=1)"
        )
        p = bf.point({"x": stat(5.0, 1.0, 2), "runs_expected": 3}, "x", 1000)
        self.assertEqual((p["mean"], p["sd"], p["n"]), (5000.0, 1000.0, 2))

    def test_axis_covers_the_data(self):
        lo, hi, ticks = bf.nice_linear(0, 1.85)
        self.assertGreaterEqual(hi, 1.85)
        self.assertEqual(lo, 0)
        self.assertEqual(ticks, sorted(ticks))
        lo, hi, ticks = bf.log_ticks(37, 63000)
        self.assertLessEqual(lo, 37)
        self.assertGreaterEqual(hi, 63000)


class Tables(unittest.TestCase):
    def test_one_row_per_load_with_mean_sd(self):
        rows = bf.table(conditions(missing_p99_at=1), bf.PRIMARY)
        self.assertEqual(
            [r["Load"] for r in rows], ["0.25x", "0.5x", "1x", "2x", "3x", "4x"]
        )
        self.assertEqual(rows[2]["TTFT P99 (ms)"], "n/a")
        self.assertIn("(n=2)", rows[3]["TPOT Mean (ms)"])
        self.assertIn("±", rows[0]["TTFT Mean (ms)"])

    def test_csv_markdown_and_latex(self):
        with tempfile.TemporaryDirectory() as tmp:
            stem = str(Path(tmp, "t"))
            bf.write_table(stem, bf.table(conditions(), bf.PRIMARY), "Cap 100%")
            tex = Path(stem + ".tex").read_text()
            self.assertIn(r"$\pm$", tex)
            self.assertIn(r"Cap 100\%", tex)
            self.assertIn(r"\toprule", tex)
            self.assertEqual(len(Path(stem + ".csv").read_text().splitlines()), 7)
            with self.assertRaises(FileExistsError):
                bf.write_table(stem, bf.table(conditions(), bf.PRIMARY), "again")


class Figures(unittest.TestCase):
    def render(self, conds, spec=bf.PRIMARY):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "f.svg")
            bf.figure(path, "T", "caption", conds, spec)
            return ET.fromstring(path.read_text())

    def test_valid_svg_with_error_bars_and_tooltips(self):
        root = self.render(conditions())
        circles = root.findall(f".//{SVG}circle")
        titles = [c.find(f"{SVG}title") for c in circles]
        tips = [t.text for t in titles if t is not None]
        # 6 loads x 3 series x 2 panels, each with a tooltip.
        self.assertEqual(len(tips), 36)
        self.assertTrue(any("±" in t for t in tips))

    def test_wide_range_uses_log_scale(self):
        texts = [t.text for t in self.render(conditions()).iter(f"{SVG}text")]
        self.assertIn("log scale", texts)
        flat = conditions(ttft=(40, 41, 42, 43, 44, 45))
        texts = [t.text for t in self.render(flat).iter(f"{SVG}text")]
        self.assertNotIn("log scale", texts)

    def test_missing_value_breaks_the_line(self):
        root = self.render(conditions(missing_p99_at=1))
        p99 = [
            p.get("d")
            for p in root.iter(f"{SVG}path")
            if p.get("stroke") == bf.SERIES[2] and p.get("stroke-width") == "2"
        ]
        # TTFT P99 has two segments around the gap; TPOT P99 has one.
        self.assertEqual(sorted(d.count("M") for d in p99), [1, 2])

    def test_reduced_n_point_is_hollow(self):
        root = self.render(conditions())
        hollow = [c for c in root.iter(f"{SVG}circle") if c.get("fill") == bf.SURFACE]
        # TPOT mean, P95 and P99 at 2x rest on 2 of 3 runs.
        self.assertEqual(len(hollow), 3)

    def test_no_data_panel(self):
        conds = conditions()
        for c in conds:
            c["ttft_mean_ms"] = c["ttft_p95_ms"] = c["ttft_p99_ms"] = stat(
                None, None, 0
            )
        texts = [t.text for t in self.render(conds).iter(f"{SVG}text")]
        self.assertIn("no data", texts)


class Notes(unittest.TestCase):
    def test_wl1_2x_variability_is_documented_as_unconfirmed(self):
        conds = conditions()
        for c in conds:
            c["condition"] = f"wl1-{c['load_label'].replace('x', '')}"
        conds[3]["condition"] = "wl1-x2"
        conds[3]["tpot_p95_ms"] = {
            "mean": 20.0,
            "sd": 3.0,
            "n": 3,
            "cv": 0.152,
            "values": [17, 20, 23],
        }
        text = "\n".join(bf.variability_notes(conds, [], 36))
        self.assertIn("wl1-x2 tpot_p95_ms", text)
        self.assertIn("15.20%", text)
        self.assertIn("has not been confirmed", text)
        self.assertIn("All 36 runs are retained", text)


if __name__ == "__main__":
    unittest.main()
