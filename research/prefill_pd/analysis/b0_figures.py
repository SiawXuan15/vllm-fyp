# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Publication tables and figures for the official B0 campaign.

Reads only a retrospective output directory (retrospective_official.py) and,
optionally, a TPOT investigation directory (tpot_investigation.py). It never
opens the campaign. WL1 and WL2 are presented separately across the six
frozen load levels; every value is the mean ± sample SD of per-run
statistics across the repetitions, with n.

  Primary:    TTFT and TPOT (mean, P95, P99)
  Secondary:  JCT (mean, P99) and achieved throughput
  Diagnostic: GPU utilization, KV cache usage, waiting requests, queue time

Outputs (OUTPUT_DIR must not exist):
  table_<wl>_<class>.csv / .md / .tex   one table per workload and class
  fig_<wl>_<class>.svg                  small multiples, mean ± 1 SD bars
  notes.md                              provenance, WL1 2x TPOT variability
  figures-manifest.json                 inputs, their SHA-256 and outputs

Figures are self-contained SVG (no plotting library is needed); convert
with any SVG tool (e.g. rsvg-convert -f pdf) for LaTeX.
"""

import argparse
import csv
import hashlib
import html
import json
import math
from datetime import datetime
from pathlib import Path

WORKLOADS = ("wl1", "wl2")

# metric key -> (column title, scale applied to the stored value)
PRIMARY = {
    "TTFT (ms)": [
        ("Mean", "ttft_mean_ms", 1),
        ("P95", "ttft_p95_ms", 1),
        ("P99", "ttft_p99_ms", 1),
    ],
    "TPOT (ms)": [
        ("Mean", "tpot_mean_ms", 1),
        ("P95", "tpot_p95_ms", 1),
        ("P99", "tpot_p99_ms", 1),
    ],
}
SECONDARY = {
    "JCT (ms)": [("Mean", "jct_mean_ms", 1), ("P99", "jct_p99_ms", 1)],
    "Achieved throughput (req/s)": [("Achieved", "throughput_req_s", 1)],
}
DIAGNOSTIC = {
    "GPU utilization, mean (%)": [
        ("Prefill", "prefill_gpu_util_mean_pct", 1),
        ("Decode", "decode_gpu_util_mean_pct", 1),
    ],
    "KV cache usage, mean (%)": [
        ("Prefill", "prefill_kv_usage_mean_pct", 1),
        ("Decode", "decode_kv_usage_mean_pct", 1),
    ],
    "Waiting requests, max of 10 s samples": [
        ("Prefill", "prefill_waiting_max", 1),
        ("Decode", "decode_waiting_max", 1),
    ],
    "Queue time, mean (ms)": [
        ("Prefill", "prefill_request_queue_time_seconds_mean_s", 1000),
        ("Decode", "decode_request_queue_time_seconds_mean_s", 1000),
    ],
}
# Diagnostic tables also carry KV max, which the figure omits.
DIAGNOSTIC_TABLE_EXTRA = {
    "KV cache usage, max (%)": [
        ("Prefill", "prefill_kv_usage_max_pct", 1),
        ("Decode", "decode_kv_usage_max_pct", 1),
    ],
}
CLASSES = {
    "primary": ("Primary metrics", PRIMARY),
    "secondary": ("Secondary metrics", SECONDARY),
    "diagnostic": ("Diagnostic measurements", DIAGNOSTIC),
}

# Reference palette, light mode (dataviz references/palette.md, slots 1-3,
# documented as validated for all pairs).
SURFACE = "#ffffff"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"
SERIES = ("#257de0", "#f47230", "#00b894")
FONT = "Helvetica, Arial, sans-serif"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def write_new(path, text):
    """Write a new file; refuses to overwrite."""
    with open(path, "x") as f:
        f.write(text)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def point(cond, key, scale):
    s = cond.get(key) or {}
    mean, sd = s.get("mean"), s.get("sd")
    return {
        "mean": mean * scale if mean is not None else None,
        "sd": sd * scale if sd is not None else None,
        "n": s.get("n", 0),
        "expected": cond["runs_expected"],
    }


def rows_for(conditions, workload):
    return sorted(
        (c for c in conditions if c["workload"] == workload),
        key=lambda c: c["load_factor"],
    )


def sig(x, digits=3):
    if x is None:
        return "n/a"
    if x == 0:
        return "0"
    d = max(0, digits - 1 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{d}f}"


def decimals(x, digits=3):
    if not x:
        return 0
    return max(0, digits - 1 - int(math.floor(math.log10(abs(x)))))


def pm(p):
    """Mean ± SD, both at the mean's precision (3 significant digits)."""
    if p["mean"] is None:
        return "n/a"
    d = decimals(p["mean"])
    if p["sd"] is None:
        sd = "n/a"
    elif p["sd"] and round(p["sd"], d) == 0:
        sd = f"<{10**-d:.{d}f}"
    else:
        sd = f"{p['sd']:.{d}f}"
    text = f"{p['mean']:.{d}f} ± {sd}"
    return text + (f" (n={p['n']})" if p["n"] < p["expected"] else "")


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def table(conds, spec):
    out = []
    for c in conds:
        row = {
            "Load": c["load_label"],
            "Offered QPS": f"{c['offered_qps']:.4g}",
            "Runs": f"{c['runs_valid']}/{c['runs_expected']}",
        }
        for title, series in spec.items():
            unit = title[title.find("(") :] if "(" in title else ""
            name = title[: title.find("(")].strip() if "(" in title else title
            for label, key, scale in series:
                row[f"{name} {label} {unit}".strip()] = pm(point(c, key, scale))
        out.append(row)
    return out


def write_table(stem, rows, caption):
    head = list(rows[0])
    with open(f"{stem}.csv", "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head)
        w.writeheader()
        w.writerows(rows)
    md = [f"**{caption}**", "", "| " + " | ".join(head) + " |"]
    md.append("|" + "---|" * len(head))
    md += ["| " + " | ".join(r[h] for h in head) + " |" for r in rows]
    write_new(f"{stem}.md", "\n".join(md) + "\n")

    def tex(s):
        return (
            s.replace("\\", r"\textbackslash{}")
            .replace("%", r"\%")
            .replace("&", r"\&")
            .replace("_", r"\_")
            .replace("±", r"$\pm$")
            .replace("×", r"$\times$")
        )

    lines = [
        r"\begin{table}[t]",
        r"\centering\small",
        r"\caption{" + tex(caption) + "}",
        r"\begin{tabular}{" + "l" * 3 + "r" * (len(head) - 3) + "}",
        r"\toprule",
        " & ".join(tex(h) for h in head) + r" \\",
        r"\midrule",
    ]
    lines += [" & ".join(tex(r[h]) for h in head) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    write_new(f"{stem}.tex", "\n".join(lines) + "\n")


# --------------------------------------------------------------------------
# SVG figures
# --------------------------------------------------------------------------

PANEL_W, PANEL_H = 360, 250
MARGIN = {"left": 62, "right": 16, "top": 52, "bottom": 54}


def nice_linear(lo, hi):
    if hi <= lo:
        hi = lo + 1
    span = hi - lo
    step = 10 ** math.floor(math.log10(span / 4))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= 5:
            step *= m
            break
    start = math.floor(lo / step) * step
    ticks, t = [start], start
    while ticks[-1] < hi - step * 1e-9:
        t += step
        ticks.append(round(t, 10))
    return ticks[0], ticks[-1], ticks


def log_ticks(lo, hi):
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    ticks = [10**e for e in range(a, b + 1)]
    if b - a <= 2:
        ticks = [
            m * 10**e for e in range(a, b + 1) for m in (1, 2, 5) if m * 10**e <= 10**b
        ]
    return 10**a, 10**b, ticks


def fmt_tick(v):
    if v >= 1000:
        return f"{v / 1000:g}k"
    return f"{v:g}"


def panel(x0, y0, title, conds, series, reference=False):
    """One small multiple: x = offered QPS (log), y = mean ± 1 SD."""
    plot_w = PANEL_W - MARGIN["left"] - MARGIN["right"]
    plot_h = PANEL_H - MARGIN["top"] - MARGIN["bottom"]
    px, py = x0 + MARGIN["left"], y0 + MARGIN["top"]
    qps = [c["offered_qps"] for c in conds]
    lx_lo, lx_hi = math.log10(min(qps)), math.log10(max(qps))
    pad = (lx_hi - lx_lo) * 0.08 or 0.1
    lx_lo, lx_hi = lx_lo - pad, lx_hi + pad

    def sx(q):
        return px + (math.log10(q) - lx_lo) / (lx_hi - lx_lo) * plot_w

    pts = [[point(c, key, scale) for c in conds] for _, key, scale in series]
    vals = [
        v
        for ser in pts
        for p in ser
        if p["mean"] is not None
        for v in (p["mean"] - (p["sd"] or 0), p["mean"] + (p["sd"] or 0))
    ]
    if reference:
        vals += qps
    out = [f'<g aria-label="{html.escape(title)}">']
    out.append(
        f'<text x="{px}" y="{y0 + 18}" font-size="13" font-weight="600" '
        f'fill="{TEXT}">{html.escape(title)}</text>'
    )
    if not vals:
        out.append(
            f'<text x="{px + plot_w / 2}" y="{py + plot_h / 2}" font-size="12" '
            f'text-anchor="middle" fill="{TEXT_2}">no data</text></g>'
        )
        return "\n".join(out)
    positive = [v for v in vals if v > 0]
    use_log = bool(positive) and max(positive) / min(positive) > 30
    if use_log:
        y_lo, y_hi, ticks = log_ticks(min(positive), max(positive))

        def sy(v):
            v = max(v, y_lo)
            return (
                py
                + plot_h
                - (
                    (math.log10(v) - math.log10(y_lo))
                    / (math.log10(y_hi) - math.log10(y_lo))
                    * plot_h
                )
            )

    else:
        y_lo, y_hi, ticks = nice_linear(min(0.0, min(vals)), max(vals))

        def sy(v):
            return py + plot_h - (v - y_lo) / (y_hi - y_lo) * plot_h

    for t in ticks:
        y = sy(t)
        out.append(
            f'<line x1="{px}" x2="{px + plot_w}" y1="{y:.1f}" y2="{y:.1f}" '
            f'stroke="{GRID}" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px - 6}" y="{y + 4:.1f}" font-size="11" text-anchor="end" '
            f'fill="{TEXT_2}">{fmt_tick(t)}</text>'
        )
    for c in conds:
        x = sx(c["offered_qps"])
        out.append(
            f'<text x="{x:.1f}" y="{py + plot_h + 16}" font-size="11" '
            f'text-anchor="middle" fill="{TEXT_2}">{html.escape(c["load_label"])}'
            f"</text>"
        )
        out.append(
            f'<text x="{x:.1f}" y="{py + plot_h + 30}" font-size="10" '
            f'text-anchor="middle" fill="{TEXT_2}">{c["offered_qps"]:.3g}</text>'
        )
    out.append(
        f'<text x="{px + plot_w / 2}" y="{py + plot_h + 46}" font-size="11" '
        f'text-anchor="middle" fill="{TEXT_2}">Load (offered QPS, log scale)'
        "</text>"
    )
    if use_log:
        out.append(
            f'<text x="{px + plot_w}" y="{y0 + 18}" font-size="10" '
            f'text-anchor="end" fill="{TEXT_2}">log scale</text>'
        )
    if reference:
        # y = offered QPS at each load; straight between loads on these axes
        # only approximately, so it is drawn through every load.
        ref = " ".join(
            f"{'M' if k == 0 else 'L'}{sx(q):.1f},{sy(q):.1f}"
            for k, q in enumerate(sorted(qps))
        )
        out.append(
            f'<path d="{ref}" fill="none" stroke="{REFERENCE}" stroke-width="1"/>'
        )
    n_series = len(series)
    for i, ((label, _, _), ser) in enumerate(zip(series, pts)):
        color = SERIES[i]
        dodge = (i - (n_series - 1) / 2) * 5
        coords = [
            (sx(c["offered_qps"]) + dodge, p)
            for c, p in zip(conds, ser)
            if p["mean"] is not None
        ]
        # A missing value breaks the line: no segment bridges a gap.
        segments, cur = [], []
        for c, p in zip(conds, ser):
            if p["mean"] is None:
                segments.append(cur)
                cur = []
            else:
                cur.append((sx(c["offered_qps"]) + dodge, sy(p["mean"])))
        segments.append(cur)
        path = " ".join(
            " ".join(
                f"{'M' if k == 0 else 'L'}{x:.1f},{y:.1f}"
                for k, (x, y) in enumerate(seg)
            )
            for seg in segments
            if len(seg) > 1
        )
        if path:
            out.append(
                f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
                'stroke-linejoin="round" stroke-linecap="round"/>'
            )
        for (x, p), c in zip(
            coords, [c for c, p in zip(conds, ser) if p["mean"] is not None]
        ):
            if p["sd"]:
                top, bot = sy(p["mean"] + p["sd"]), sy(p["mean"] - p["sd"])
                out.append(
                    f'<path d="M{x:.1f},{top:.1f}V{bot:.1f}M{x - 3:.1f},'
                    f'{top:.1f}H{x + 3:.1f}M{x - 3:.1f},{bot:.1f}H{x + 3:.1f}" '
                    f'stroke="{color}" stroke-width="1.5" fill="none"/>'
                )
            full = p["n"] >= p["expected"]
            tip = (
                f"{title} {label}, {c['load_label']} ({c['offered_qps']:.4g} QPS): "
                f"{pm(p)}" + ("" if full else f"; {p['n']} of {p['expected']} runs")
            )
            out.append(
                f'<circle cx="{x:.1f}" cy="{sy(p["mean"]):.1f}" r="4" '
                f'fill="{color if full else SURFACE}" stroke="'
                f'{SURFACE if full else color}" stroke-width="2">'
                f"<title>{html.escape(tip)}</title></circle>"
            )
    if n_series > 1 or reference:
        lx = px
        for i, (label, _, _) in enumerate(series):
            out.append(
                f'<line x1="{lx}" x2="{lx + 14}" y1="{y0 + 33}" y2="{y0 + 33}" '
                f'stroke="{SERIES[i]}" stroke-width="2"/>'
                f'<circle cx="{lx + 7}" cy="{y0 + 33}" r="3.5" fill="{SERIES[i]}"/>'
                f'<text x="{lx + 19}" y="{y0 + 37}" font-size="11" fill="{TEXT}">'
                f"{html.escape(label)}</text>"
            )
            lx += 24 + 7 * len(label)
        if reference:
            out.append(
                f'<line x1="{lx}" x2="{lx + 14}" y1="{y0 + 33}" y2="{y0 + 33}" '
                f'stroke="{REFERENCE}" stroke-width="1"/>'
                f'<text x="{lx + 19}" y="{y0 + 37}" font-size="11" fill="{TEXT}">'
                "Offered QPS</text>"
            )
    out.append("</g>")
    return "\n".join(out)


def figure(path, title, caption, conds, spec, throughput_reference=False):
    panels = list(spec.items())
    cols = 2
    rows = math.ceil(len(panels) / cols)
    width = PANEL_W * cols
    caption_lines = wrap(caption, 110)
    height = 36 + PANEL_H * rows + 16 * len(caption_lines) + 10
    body = []
    for k, (ptitle, series) in enumerate(panels):
        x0 = (k % cols) * PANEL_W
        y0 = 36 + (k // cols) * PANEL_H
        body.append(
            panel(
                x0,
                y0,
                ptitle,
                conds,
                series,
                reference=throughput_reference and ptitle.startswith("Achieved"),
            )
        )
    cap_y = 36 + PANEL_H * rows + 12
    caption_svg = "".join(
        f'<text x="12" y="{cap_y + 16 * i}" font-size="11" fill="{TEXT_2}">'
        f"{html.escape(line)}</text>"
        for i, line in enumerate(caption_lines)
    )
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" role="img" '
        f'font-family="{FONT}">'
        f"<title>{html.escape(title)}</title>"
        f'<rect width="100%" height="100%" fill="{SURFACE}"/>'
        f'<text x="12" y="22" font-size="15" font-weight="600" fill="{TEXT}">'
        f"{html.escape(title)}</text>" + "\n".join(body) + caption_svg + "</svg>\n"
    )
    write_new(path, svg)


def wrap(text, width):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return lines + ([cur] if cur else [])


# --------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------


def variability_notes(conditions, tpot_rows, runs, cv_limit=0.10):
    lines = ["## Run-to-run variability of the primary metrics", ""]
    high = [
        (c["condition"], key, c[key])
        for c in conditions
        for key in (k for _, ser in PRIMARY.items() for _, k, _ in ser)
        if c[key].get("cv") is not None and c[key]["cv"] > cv_limit
    ]
    if high:
        lines.append(
            f"Primary statistics with CV > {cv_limit:.0%} across repetitions "
            "(CV from n = 3 is itself imprecise):"
        )
        lines.append("")
        for cid, key, s in high:
            vals = ", ".join(sig(v) for v in s["values"] if v is not None)
            lines.append(
                f"- {cid} {key}: mean {sig(s['mean'])}, SD {sig(s['sd'])}, "
                f"CV {s['cv']:.1%}; per repetition {vals}"
            )
    else:
        lines.append(f"No primary statistic has CV > {cv_limit:.0%}.")
    w = next((c for c in conditions if c["condition"] == "wl1-x2"), None)
    lines += ["", "## WL1 at 2x load: TPOT variability (cause unconfirmed)", ""]
    if w:
        for key in ("tpot_mean_ms", "tpot_p95_ms", "tpot_p99_ms"):
            s = w[key]
            vals = ", ".join(sig(v) for v in s["values"] if v is not None)
            cv = f"{s['cv']:.2%}" if s.get("cv") is not None else "n/a"
            lines.append(
                f"- {key}: mean {sig(s['mean'])} ms, SD {sig(s['sd'])} ms, "
                f"CV {cv} (n={s['n']}); per repetition {vals}"
            )
    if tpot_rows:
        lines += [
            "",
            "Exploratory between-repetition SD versus within-run bootstrap SE "
            "(tpot_investigation.py). Assumption-dependent; a ratio within "
            "0.16-1.92 does not establish that there is no run-level effect:",
            "",
            "| statistic | SD | SE request | SE user | SE block | SD/SE request "
            "| SD/SE user | SD/SE block |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for r in tpot_rows:
            if r["condition"] != "wl1-x2":
                continue
            cells = [
                r.get(k) or "n/a"
                for k in (
                    "between_rep_sd",
                    "se_request",
                    "se_user_cluster",
                    "se_time_block",
                    "sd_over_se_request",
                    "sd_over_se_user_cluster",
                    "sd_over_se_time_block",
                )
            ]
            cells = [sig(float(x)) if x != "n/a" else x for x in cells]
            lines.append(f"| {r['statistic']} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "The cause of this variability has not been confirmed. Candidate "
        "explanations - sampling noise of tail percentiles over few requests, "
        "different decode batch composition, transient stalls, client or proxy "
        "streaming effects, and hardware state or run order - are hypotheses "
        f"only. All {runs} runs are retained unchanged and no additional "
        "repetitions were run. TPOT tail percentiles at this condition should "
        "be compared with E1 with this uncertainty stated.",
    ]
    return lines


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--retrospective-dir", type=Path, required=True)
    parser.add_argument("--tpot-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    retro = args.retrospective_dir.resolve()
    summary_path = retro / "retrospective-summary.json"
    s = json.loads(summary_path.read_text())
    campaign_root = Path(s["inputs"]["campaign_root"]).resolve()
    out = args.output_dir.resolve()
    if out == campaign_root or campaign_root in out.parents:
        parser.error("--output-dir must be outside the campaign root")
    if out.exists():
        parser.error(f"{out} already exists; outputs are never overwritten")
    tpot_rows, tpot_path = [], None
    if args.tpot_dir:
        tpot_path = args.tpot_dir.resolve() / "tpot_uncertainty.csv"
        with open(tpot_path, newline="") as f:
            tpot_rows = list(csv.DictReader(f))

    checks = s["checks"]
    conditions = s["conditions"]
    n_exp = {c["runs_expected"] for c in conditions}
    reps = n_exp.pop() if len(n_exp) == 1 else None
    out.mkdir(parents=True)
    written = []
    for wl in WORKLOADS:
        conds = rows_for(conditions, wl)
        if not conds:
            continue
        for cls, (name, spec) in CLASSES.items():
            caption = (
                f"{wl.upper()} {name.lower()}: mean ± sample SD across "
                f"{reps or 'the'} repetitions (fixed arrival seed 0); (n=k) marks "
                "fewer available runs; n/a means not available."
            )
            tspec = spec | (DIAGNOSTIC_TABLE_EXTRA if cls == "diagnostic" else {})
            stem = out / f"table_{wl}_{cls}"
            write_table(str(stem), table(conds, tspec), caption)
            written += [f"{stem.name}.{e}" for e in ("csv", "md", "tex")]
            fig = out / f"fig_{wl}_{cls}.svg"
            fig_caption = (
                f"Points: mean of per-run statistics; error bars: ±1 sample SD "
                f"across {reps or 'the'} repetitions (not a confidence interval). "
                "Hollow points rest on fewer runs. Points at the same load are "
                "offset slightly for legibility."
                + (
                    " Waiting and KV usage come from 10 s scheduler log "
                    "samples and are indicative only; GPU utilization is "
                    "nvidia-smi utilization.gpu, not SM occupancy."
                    if cls == "diagnostic"
                    else ""
                )
                + (
                    " Grey line: offered QPS at each load."
                    if cls == "secondary"
                    else ""
                )
            )
            figure(
                fig,
                f"{wl.upper()} - {name}",
                fig_caption,
                conds,
                spec,
                throughput_reference=cls == "secondary",
            )
            written.append(fig.name)

    notes = [
        "# B0 official campaign: tables, figures and notes",
        "",
        f"- Campaign: `{s['campaign']}`; benchmark commit "
        f"`{s['inputs']['expected_commit']}`",
        f"- Retrospective: `{retro}` (SHA-256 of summary "
        f"`{sha256(summary_path)[:16]}`)",
        f"- Runs: {checks['runs_selected']}/{checks['runs_expected']}; complete="
        f"{checks['complete']}; all requests succeeded="
        f"{checks['all_requests_succeeded']}; campaign unchanged by the "
        f"retrospective: {checks['read_only']['campaign_unchanged']}",
        f"- Frozen QPS grid matches: {checks['frozen_qps_grid_matches']}",
        "",
        "Primary metrics are TTFT and TPOT; JCT and throughput are secondary; "
        "GPU utilization, KV cache usage and queueing are diagnostic context. "
        "Values are mean ± sample SD across repetitions; error bars show ±1 SD, "
        "not confidence intervals (Student-t intervals are in the "
        "retrospective's conditions.csv). WL1 and WL2 are presented separately.",
        "",
        "TPOT is the client-side first-to-last text-chunk span divided by 15 "
        "(16 output tokens); fewer intervals may be observed when chunks carry "
        "several tokens or empty text (docs/official-b0.md §11).",
        "",
    ]
    if not checks["complete"]:
        notes.insert(2, "> **INCOMPLETE CAMPAIGN** - see the retrospective issues.\n")
    notes += variability_notes(conditions, tpot_rows, checks["runs_selected"])
    write_new(out / "notes.md", "\n".join(notes) + "\n")
    written.append("notes.md")
    manifest = {
        "generated": datetime.now().astimezone().isoformat(),
        "script_sha256": sha256(Path(__file__)),
        "inputs": {
            "retrospective_summary": str(summary_path),
            "retrospective_summary_sha256": sha256(summary_path),
            "tpot_uncertainty": str(tpot_path) if tpot_path else None,
            "tpot_uncertainty_sha256": sha256(tpot_path) if tpot_path else None,
        },
        "outputs": sorted(written),
    }
    write_new(out / "figures-manifest.json", json.dumps(manifest, indent=2) + "\n")
    print(f"Wrote {len(written)} files to {out}")


if __name__ == "__main__":
    main()
