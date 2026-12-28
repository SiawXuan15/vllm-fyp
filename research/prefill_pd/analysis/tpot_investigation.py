# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read-only TPOT variability investigation for the official B0 campaign.

Selects the same attempts as analyze_official/retrospective_official and
reports, per repetition of each focus condition (default wl1-x2):

  - the client TPOT distribution, its outliers and its drift over the run;
  - within-run sampling uncertainty of mean/P95/P99 TPOT (request, user-
    cluster and arrival-time-block bootstrap) versus the between-repetition
    SD, for every condition (exploratory, assumption-dependent);
  - client-observed decode concurrency (requests between first and last
    token) and its association with per-request TPOT;
  - decode-worker histograms between the metric snapshots: inter-token
    latency, per-request time per output token and tokens per engine step;
  - worker diagnostics: queueing, KV usage, preemptions, NIXL transfer time,
    GPU utilization, clocks and the 10 s scheduler samples.

Everything is an observation. Hypotheses are listed separately in report.md
with the observation that bears on each; none is asserted.

Outputs (OUTPUT_DIR must not exist and must be outside the campaign):
  tpot-investigation.json   everything, machine-readable
  tpot_uncertainty.csv      per condition and statistic: between-rep SD
                            versus within-run bootstrap SE
  tpot_runs.csv             per focus run: distribution and diagnostics
  tpot_outliers.csv         per focus run: slowest requests
  tpot_drift.csv            per focus run: TPOT by arrival decile
  report.md                 observations and hypotheses
"""

import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import regex as re  # noqa: E402
from analyze_bottlenecks import LOG, metrics  # noqa: E402
from analyze_official import COMMIT, campaign, load_manifest, load_traces  # noqa: E402
from error_classification import OFFSETS, split_log  # noqa: E402
from retrospective_official import (  # noqa: E402
    LOG_TIME,
    ROOT,
    across,
    analyze_run,
    fingerprint,
    log_time,
    parse_started,
    write_csv,
    write_text,
)

LE = re.compile(r'(?:^|,)le="([^"]+)"')
SERVER_HISTOGRAMS = {
    "inter_token_latency": "vllm:inter_token_latency_seconds",
    "request_time_per_output_token": "vllm:request_time_per_output_token_seconds",
    "iteration_tokens": "vllm:iteration_tokens_total",
}
STATS = ("mean", "p95", "p99")
BOOTSTRAPS = ("request", "user_cluster", "time_block")
MIN_GROUPS = 10
# 95% range of s / sigma for n = 3: sqrt(chi2_2(0.025) / 2), sqrt(chi2_2(0.975) / 2).
SD_RATIO_95 = (0.16, 1.92)
OUTLIERS = 10


# --------------------------------------------------------------------------
# Distributions
# --------------------------------------------------------------------------


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else None


def summary(v):
    v = np.asarray(v, dtype=float)
    if v.size == 0:
        return {"n": 0} | dict.fromkeys(
            ("mean", "sd", "p50", "p90", "p95", "p99", "max"), None
        )
    return {
        "n": int(v.size),
        "mean": float(v.mean()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else None,
        "p50": pct(v, 50),
        "p90": pct(v, 90),
        "p95": pct(v, 95),
        "p99": pct(v, 99),
        "max": float(v.max()),
    }


def bootstrap_se(v, reps, seed, groups=None):
    """Bootstrap SE of the mean, P95 and P99 within one run.

    Without groups, requests are resampled independently (assumes
    independent requests). With groups, whole groups are resampled
    (cluster bootstrap), keeping correlation within a group. Returns None
    values when there are fewer than MIN_GROUPS groups.
    """
    v = np.asarray(v, dtype=float)
    if v.size < 2:
        return dict.fromkeys(STATS)
    rng = np.random.default_rng(seed)
    if groups is None:
        s = [v[rng.integers(0, v.size, v.size)] for _ in range(reps)]
    else:
        labels = np.asarray(groups)
        members = [np.flatnonzero(labels == g) for g in np.unique(labels)]
        if len(members) < MIN_GROUPS:
            return dict.fromkeys(STATS)
        s = [
            v[
                np.concatenate(
                    [members[i] for i in rng.integers(0, len(members), len(members))]
                )
            ]
            for _ in range(reps)
        ]
    stats = {
        "mean": [x.mean() for x in s],
        "p95": [np.percentile(x, 95) for x in s],
        "p99": [np.percentile(x, 99) for x in s],
    }
    return {k: float(np.std(x, ddof=1)) for k, x in stats.items()}


def bootstrap_variants(ok, tpot, reps, seed, block_s):
    """Request-level, user-cluster and arrival-time-block bootstrap SEs."""
    users = [r.get("user_id") for r in ok]
    arrival = np.array([r["actual_arrival"] for r in ok], dtype=float)
    out = {
        "request": bootstrap_se(tpot, reps, seed),
        "user_cluster": bootstrap_se(tpot, reps, seed, users)
        if all(u is not None for u in users)
        else dict.fromkeys(STATS),
        "time_block": bootstrap_se(tpot, reps, seed, np.floor(arrival / block_s)),
    }
    return out, {
        "users": len(set(users)),
        "time_blocks": len(set(np.floor(arrival / block_s).tolist())),
        "block_s": block_s,
    }


def rank(v):
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    # Average ties.
    for x in np.unique(v):
        tie = v == x
        if tie.sum() > 1:
            r[tie] = r[tie].mean()
    return r


def correlation(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return {"n": int(x.size), "pearson": None, "spearman": None}
    return {
        "n": int(x.size),
        "pearson": float(np.corrcoef(x, y)[0, 1]),
        "spearman": float(np.corrcoef(rank(x), rank(y))[0, 1]),
    }


# --------------------------------------------------------------------------
# Client-observed decode concurrency
# --------------------------------------------------------------------------


def decode_windows(ok):
    """[first token, completion] per request, client clock (s from start)."""
    start = np.array([r["actual_arrival"] + r["ttft"] for r in ok], dtype=float)
    end = np.array([r["actual_arrival"] + r["jct"] for r in ok], dtype=float)
    return start, end


def concurrency_per_request(start, end):
    """Mean number of requests in decode during each request's own window."""
    if start.size == 0:
        return np.array([])
    overlap = np.clip(
        np.minimum(end[:, None], end[None, :])
        - np.maximum(start[:, None], start[None, :]),
        0,
        None,
    )
    length = end - start
    with np.errstate(divide="ignore", invalid="ignore"):
        out = overlap.sum(axis=1) / length
    out[length <= 0] = np.nan
    return out


def concurrency_profile(start, end):
    """Time-weighted distribution of requests in decode over the run."""
    if start.size == 0:
        return {"time_weighted_mean": None, "p95": None, "max": None}
    events = sorted([(t, 1) for t in start] + [(t, -1) for t in end])
    level, prev, weights, levels = 0, events[0][0], [], []
    for t, d in events:
        if t > prev:
            weights.append(t - prev)
            levels.append(level)
        level += d
        prev = t
    w, lv = np.array(weights), np.array(levels)
    if w.sum() == 0:
        return {"time_weighted_mean": None, "p95": None, "max": None}
    order = np.argsort(lv)
    cum = np.cumsum(w[order]) / w.sum()
    return {
        "time_weighted_mean": float((w * lv).sum() / w.sum()),
        "p95": float(lv[order][np.searchsorted(cum, 0.95)]),
        "max": float(lv.max()),
    }


# --------------------------------------------------------------------------
# Server-side histograms (decode worker)
# --------------------------------------------------------------------------


def histogram(before, after, name):
    """Delta histogram between snapshots: cumulative buckets, sum, count."""

    def buckets(snapshot):
        out = {}
        for (metric, labels), value in snapshot.items():
            if metric != name + "_bucket":
                continue
            m = LE.search(labels)
            if m:
                le = float("inf") if m.group(1) == "+Inf" else float(m.group(1))
                out[le] = out.get(le, 0.0) + value
        return out

    def scalar(snapshot, suffix):
        vals = [v for (m, _), v in snapshot.items() if m == name + suffix]
        return sum(vals) if vals else None

    b_after = buckets(after)
    if not b_after:
        return None
    b_before = buckets(before)
    cum = sorted((le, c - b_before.get(le, 0.0)) for le, c in b_after.items())
    s_after, s_before = scalar(after, "_sum"), scalar(before, "_sum") or 0.0
    n_after, n_before = scalar(after, "_count"), scalar(before, "_count") or 0.0
    if s_after is None or n_after is None or any(c < 0 for _, c in cum):
        return None
    return {"buckets": cum, "sum": s_after - s_before, "count": n_after - n_before}


def hist_quantile(h, q):
    """Prometheus-style linear interpolation within cumulative buckets."""
    if not h or not h["count"]:
        return None
    total = h["buckets"][-1][1]
    if total <= 0:
        return None
    target = q * total
    prev_le, prev_c = 0.0, 0.0
    for le, c in h["buckets"]:
        if c >= target:
            if le == float("inf"):
                return prev_le
            if c == prev_c:
                return le
            return prev_le + (le - prev_le) * (target - prev_c) / (c - prev_c)
        prev_le, prev_c = le, c
    return prev_le


def hist_summary(h, scale=1.0):
    if not h or not h["count"]:
        return None
    total = h["buckets"][-1][1]
    return {
        "count": h["count"],
        "mean": h["sum"] / h["count"] * scale,
        "p50": _scaled(hist_quantile(h, 0.50), scale),
        "p95": _scaled(hist_quantile(h, 0.95), scale),
        "p99": _scaled(hist_quantile(h, 0.99), scale),
        "fraction_above": {
            f"{le * scale:g}": (total - c) / total
            for le, c in h["buckets"]
            if le != float("inf") and total
        },
        "note": "bucket-interpolated quantiles; resolution limited by buckets",
    }


def _scaled(x, scale):
    return x * scale if x is not None else None


def server_side(attempt, role):
    b = attempt / f"{role}-metrics-before.txt"
    a = attempt / f"{role}-metrics-after.txt"
    if not (b.exists() and a.exists()):
        return dict.fromkeys(SERVER_HISTOGRAMS)
    before, after = metrics(b), metrics(a)
    out = {}
    for key, name in SERVER_HISTOGRAMS.items():
        scale = 1.0 if key == "iteration_tokens" else 1000.0
        out[key] = hist_summary(histogram(before, after, name), scale)
    return out


def scheduler_timeline(attempt, role, data):
    """Timestamped 10 s scheduler samples within the benchmark window."""
    offsets_path = attempt / OFFSETS
    offsets = json.loads(offsets_path.read_text()) if offsets_path.exists() else {}
    runtime, _, _ = split_log(attempt / f"{role}.log", offsets)
    started = parse_started(attempt / "started-at.txt")
    start, end = data.get("start_unix"), data.get("end_unix")
    rows = []
    for line in runtime.splitlines():
        m, t = LOG.search(line), LOG_TIME.search(line)
        if not m or not t or started is None or start is None:
            continue
        ts = log_time(t, started)
        if start <= ts <= end + 11:
            rows.append(
                {
                    "t_s": round(ts - start, 1),
                    "running": float(m.group(1)),
                    "waiting": float(m.group(2)),
                    "kv_pct": float(m.group(3)),
                }
            )
    return rows


# --------------------------------------------------------------------------
# Per run
# --------------------------------------------------------------------------


def focus_run(sel, cond, manifest, boot, seed, block_s):
    attempt = Path(sel["path"])
    data = json.loads((attempt / "result.json").read_text())
    ok = [
        r
        for r in data["results"]
        if r["success"] and r.get("tpot") is not None and r.get("ttft") is not None
    ]
    run, *_ = analyze_run(sel, cond, manifest)
    tpot = np.array([r["tpot"] * 1000 for r in ok])
    start, end = decode_windows(ok)
    conc = concurrency_per_request(start, end)
    order = np.argsort(-tpot)[:OUTLIERS]
    median = pct(tpot, 50)
    arrival = np.array([r["actual_arrival"] for r in ok])
    deciles = np.array_split(np.argsort(arrival, kind="stable"), 10)
    w = run["workers"]
    se, groups = bootstrap_variants(ok, tpot, boot, seed, block_s)
    return {
        "run_id": sel["run_id"],
        "repetition": sel["repetition"],
        "job_id": run["job_id"],
        "position_in_job": run["position_in_job"],
        "started_at": run["started_at"],
        "requests_with_tpot": len(ok),
        "client_tpot_ms": summary(tpot),
        "client_tpot_bootstrap_se_ms": se,
        "bootstrap_groups": groups,
        "requests_above_1_5x_median": int((tpot > 1.5 * median).sum())
        if median
        else None,
        "requests_above_2x_median": int((tpot > 2 * median).sum()) if median else None,
        "client_ttft_ms": summary([r["ttft"] * 1000 for r in ok]),
        "decode_concurrency_client": concurrency_profile(start, end)
        | {"per_request": summary(conc[np.isfinite(conc)])},
        "tpot_vs_concurrency": correlation(conc, tpot),
        "tpot_vs_input_tokens": correlation(
            [r.get("input_tokens") or np.nan for r in ok], tpot
        ),
        "outliers": [
            {
                "request_index": ok[i]["request_index"],
                "user_id": ok[i]["user_id"],
                "actual_arrival_s": ok[i]["actual_arrival"],
                "input_tokens": ok[i].get("input_tokens"),
                "ttft_ms": ok[i]["ttft"] * 1000,
                "tpot_ms": float(tpot[i]),
                "jct_ms": ok[i]["jct"] * 1000,
                "decode_concurrency": float(conc[i]),
            }
            for i in order
        ],
        "drift_by_arrival_decile": [
            {
                "decile": k + 1,
                "arrival_from_s": float(arrival[d].min()),
                "arrival_to_s": float(arrival[d].max()),
                "n": len(d),
                "tpot_mean_ms": float(tpot[d].mean()),
                "tpot_p95_ms": pct(tpot[d], 95),
                "decode_concurrency_mean": float(np.nanmean(conc[d])),
            }
            for k, d in enumerate(deciles)
            if len(d)
        ],
        "server_decode": server_side(attempt, "decode"),
        "server_prefill_iteration_tokens": server_side(attempt, "prefill")[
            "iteration_tokens"
        ],
        "workers": {
            role: {
                k: w[role].get(k)
                for k in (
                    "stats_samples",
                    "running_mean",
                    "running_max",
                    "waiting_mean",
                    "waiting_max",
                    "kv_usage_mean_pct",
                    "kv_usage_max_pct",
                    "preemptions",
                    "gen_tps_mean",
                    "nixl_xfer_time_seconds_mean_s",
                    "request_queue_time_seconds_mean_s",
                    "inter_token_latency_seconds_mean_s",
                    "gpu_util_mean_pct",
                    "gpu_util_p95_pct",
                    "gpu_busy_fraction",
                    "gpu_sm_clock_before_mhz",
                    "gpu_temp_before_c",
                )
            }
            | {"nixl_failed_transfers": w[role]["nixl"]["failed_transfers"]}
            for role in ("prefill", "decode")
        },
        "decode_scheduler_timeline": scheduler_timeline(attempt, "decode", data),
    }


def derived_gap(fr):
    """Client TPOT mean minus decode-worker per-request TPOT mean (derived)."""
    server = (fr["server_decode"] or {}).get("request_time_per_output_token")
    client = fr["client_tpot_ms"]["mean"]
    if not server or client is None:
        return None
    return client - server["mean"]


def uncertainty(official, manifest, boot, seed, block_s):
    """Between-repetition SD versus mean within-run bootstrap SE (exploratory).

    Three resampling schemes: independent requests, whole users (shared
    prefixes and spacing) and fixed arrival-time blocks (requests decoding
    together). Requests sharing batches are correlated, so the request-level
    SE is likely too small and its SD/SE ratio too large.
    """
    by_cond = {}
    for entry in official["runs"]:
        sel = entry["selected"]
        if not sel:
            continue
        data = json.loads((Path(sel["path"]) / "result.json").read_text())
        ok = [r for r in data["results"] if r["success"] and r.get("tpot") is not None]
        v = np.array([r["tpot"] * 1000 for r in ok])
        se, groups = bootstrap_variants(ok, v, boot, seed, block_s)
        by_cond.setdefault(entry["condition"], []).append((summary(v), se, groups))
    rows = []
    for cond in manifest["conditions"]:
        runs = by_cond.get(cond["id"], [])
        for stat in STATS:
            a = across([s[stat] for s, _, _ in runs])
            row = {
                "condition": cond["id"],
                "statistic": f"tpot_{stat}_ms",
                "n_runs": a["n"],
                "mean": a["mean"],
                "between_rep_sd": a["sd"],
                "cv": a["cv"],
            }
            for scheme in BOOTSTRAPS:
                ses = [se[scheme][stat] for _, se, _ in runs]
                ses = [x for x in ses if x is not None]
                within = statistics.mean(ses) if len(ses) == len(runs) and ses else None
                row[f"se_{scheme}"] = within
                row[f"sd_over_se_{scheme}"] = (
                    a["sd"] / within if a["sd"] is not None and within else None
                )
            row["users_min"] = min((g["users"] for *_, g in runs), default=None)
            row["time_blocks_min"] = min(
                (g["time_blocks"] for *_, g in runs), default=None
            )
            row["values"] = ";".join(
                f"{s[stat]:.4f}" for s, _, _ in runs if s[stat] is not None
            )
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

HYPOTHESES = (
    (
        "H1 Tail-percentile sampling noise",
        "P95/P99 of a few hundred per-request TPOTs rest on a handful of "
        "requests; their run-to-run spread may be no larger than their "
        "within-run sampling error.",
        "tpot_uncertainty.csv, read across all three resampling schemes. "
        "Exploratory only: a ratio inside the reference range does not show "
        "that no run-level effect exists, and a ratio above it under the "
        "request scheme alone may reflect within-run correlation.",
    ),
    (
        "H2 Decode batch size differs between runs",
        "More concurrent decodes make each decode step longer.",
        "decode_concurrency_client, server iteration_tokens and tpot_vs_"
        "concurrency per run.",
    ),
    (
        "H3 Transient stalls",
        "Short engine or transfer stalls (scheduling, NIXL handshakes, "
        "Python GC) inflate the TPOT of requests decoding at that moment.",
        "Outliers clustered in arrival time; server inter-token latency tail "
        "(fraction_above) differing between runs.",
    ),
    (
        "H4 Client or proxy streaming effects",
        "SSE chunk coalescing, empty-text chunks or proxy forwarding shift "
        "the first or last client timestamp without a change in engine "
        "timing.",
        "client_minus_server_tpot_ms differing between runs while server "
        "histograms agree.",
    ),
    (
        "H5 Hardware state or run order",
        "Clocks, temperature or position in the job change decode speed.",
        "position_in_job, gpu_sm_clock_before_mhz and gpu_temp_before_c.",
    ),
)


def ms(seconds):
    return seconds * 1000 if seconds is not None else None


def fmt(x, d=2):
    return "n/a" if x is None else f"{x:.{d}f}"


def report(ctx):
    t = "client_tpot_ms"
    lines = [
        "# TPOT variability investigation",
        "",
        f"Campaign `{ctx['campaign']}`; focus: {', '.join(ctx['focus'])}. "
        "All numbers below are observations computed from the raw results; "
        "hypotheses are listed separately and are not asserted.",
        "",
        "## Within-run sampling error versus between-repetition spread (exploratory)",
        "",
        "SD is across repetitions. SE is the within-run bootstrap SE "
        f"({ctx['bootstrap']} resamples, averaged over runs) under three "
        "schemes: independent requests; whole users (requests sharing a prompt "
        "prefix and spacing); and fixed "
        f"{ctx['block_s']:g} s arrival-time blocks (requests decoding "
        "together). Requests that share decode batches or arrive close "
        "together are correlated, which the request scheme ignores; its SE is "
        "then too small and SD/SE too large. Cluster schemes keep that "
        "correlation only within a cluster and need enough clusters (SE is "
        f"n/a below {MIN_GROUPS}); with 10–20 clusters their SE is itself "
        "imprecise, and with one request per user (WL2) the user scheme "
        "equals the request scheme. All schemes treat the percentile of one run "
        "as the target and understate the error of P99 from few requests.",
        "",
        "Reference range (assumption-dependent approximation): if runs were "
        "independent, normally distributed and their true SD equalled the "
        f"within-run SE, SD/SE from 3 runs would fall between {SD_RATIO_95[0]} "
        f"and {SD_RATIO_95[1]} in 95% of campaigns (chi-square, 2 df). This is "
        "a screen, not a test. A ratio inside the range does not establish "
        "that there is no run-level effect; with 3 runs such an effect would "
        "have to be large to show.",
        "",
        "| condition | statistic | n | mean (ms) | SD | CV | SE request | "
        "SE user | SE block | SD/SE request | SD/SE user | SD/SE block |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ctx["uncertainty"]:
        lines.append(
            f"| {r['condition']} | {r['statistic']} | {r['n_runs']} | "
            f"{fmt(r['mean'])} | {fmt(r['between_rep_sd'])} | {fmt(r['cv'], 3)} | "
            + " | ".join(fmt(r[f"se_{b}"]) for b in BOOTSTRAPS)
            + " | "
            + " | ".join(fmt(r[f"sd_over_se_{b}"]) for b in BOOTSTRAPS)
            + " |"
        )
    lines += [
        "",
        "## TPOT measurement limitations",
        "",
        "Client TPOT = (last text-chunk time − first text-chunk time) / "
        "(output tokens − 1), timed on the client as each streamed line "
        "arrives. With 16 output tokens the divisor is 15, but fewer than 15 "
        "token-to-token intervals may be observed: a chunk can carry several "
        "tokens, and chunks with empty text are not timed. If the first or "
        "last token arrives in an empty or merged chunk, the measured span "
        "changes. Greedy decoding with fixed prompts does not guarantee "
        "identical tokens or chunk boundaries across runs or between B0 and "
        "E1 (batching changes numerics). The client does not record chunk "
        "counts, so these effects cannot be quantified from existing results.",
        "",
    ]
    for cid, runs in ctx["focus_runs"].items():
        lines += [
            "",
            f"## {cid}: per repetition",
            "",
            "| | " + " | ".join(r["repetition"] for r in runs) + " |",
            "|---|" + "---|" * len(runs),
        ]

        def row(title, fn, runs=runs):
            return f"| {title} | " + " | ".join(fn(r) for r in runs) + " |"

        lines += [
            row("job / position", lambda r: f"{r['job_id']} / {r['position_in_job']}"),
            row("TPOT mean (ms)", lambda r: fmt(r[t]["mean"])),
            row("TPOT P50", lambda r: fmt(r[t]["p50"])),
            row("TPOT P95", lambda r: fmt(r[t]["p95"])),
            row("TPOT P99", lambda r: fmt(r[t]["p99"])),
            row("TPOT max", lambda r: fmt(r[t]["max"])),
            *(
                row(
                    f"{stat.upper()} SE request / user / block",
                    lambda r, stat=stat: " / ".join(
                        fmt(r["client_tpot_bootstrap_se_ms"][b][stat])
                        for b in BOOTSTRAPS
                    ),
                )
                for stat in ("p95", "p99")
            ),
            row(
                "users / time blocks",
                lambda r: f"{r['bootstrap_groups']['users']} / "
                f"{r['bootstrap_groups']['time_blocks']}",
            ),
            row("requests > 2× median", lambda r: str(r["requests_above_2x_median"])),
            row(
                "decode concurrency (client, time-weighted)",
                lambda r: fmt(r["decode_concurrency_client"]["time_weighted_mean"]),
            ),
            row(
                "Spearman TPOT vs concurrency",
                lambda r: fmt(r["tpot_vs_concurrency"]["spearman"]),
            ),
            row(
                "server ITL mean / P99 (ms)",
                lambda r: "/".join(
                    fmt((r["server_decode"]["inter_token_latency"] or {}).get(k))
                    for k in ("mean", "p99")
                ),
            ),
            row(
                "server tokens per step mean / P95",
                lambda r: "/".join(
                    fmt((r["server_decode"]["iteration_tokens"] or {}).get(k), 1)
                    for k in ("mean", "p95")
                ),
            ),
            row(
                "client − server TPOT (ms, derived)",
                lambda r: fmt(r["client_minus_server_tpot_ms"]),
            ),
            row(
                "decode running mean / max",
                lambda r: f"{fmt(r['workers']['decode']['running_mean'], 1)} / "
                f"{fmt(r['workers']['decode']['running_max'], 0)}",
            ),
            row(
                "decode waiting max",
                lambda r: fmt(r["workers"]["decode"]["waiting_max"], 0),
            ),
            row(
                "decode KV max (%)",
                lambda r: fmt(r["workers"]["decode"]["kv_usage_max_pct"], 1),
            ),
            row("preemptions", lambda r: fmt(r["workers"]["decode"]["preemptions"], 0)),
            row(
                "NIXL xfer mean (ms)",
                lambda r: fmt(
                    ms(r["workers"]["decode"]["nixl_xfer_time_seconds_mean_s"])
                ),
            ),
            row(
                "decode GPU util mean (%)",
                lambda r: fmt(r["workers"]["decode"]["gpu_util_mean_pct"], 1),
            ),
            row(
                "decode SM clock before (MHz)",
                lambda r: fmt(r["workers"]["decode"]["gpu_sm_clock_before_mhz"], 0),
            ),
        ]
    lines += ["", "## Hypotheses (not findings)", ""]
    for title, claim, evidence in HYPOTHESES:
        lines += [f"- **{title}.** {claim} Evidence to read: {evidence}"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--campaign-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "configs/official-conditions.json"
    )
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--condition", action="append", dest="focus")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--block-seconds",
        type=float,
        default=2.0,
        help="arrival-time block length for the block bootstrap",
    )
    args = parser.parse_args()
    focus = args.focus or ["wl1-x2"]

    if not COMMIT.fullmatch(args.expected_commit):
        parser.error("--expected-commit must be a full 40-character commit hash")
    root_dir = args.campaign_root.resolve()
    out = args.output_dir.resolve()
    if out == root_dir or root_dir in out.parents:
        parser.error("--output-dir must be outside the campaign root")
    if out.exists():
        parser.error(f"{out} already exists; outputs are never overwritten")
    manifest = load_manifest(args.manifest)
    unknown = [c for c in focus if c not in manifest["_by_id"]]
    if unknown:
        parser.error(f"unknown condition(s): {', '.join(unknown)}")
    marker = root_dir / "campaign.json"
    found = json.loads(marker.read_text()).get("campaign") if marker.exists() else None
    if found != manifest["campaign"]:
        raise SystemExit(
            f"Campaign root belongs to {found!r}, not {manifest['campaign']!r}"
        )

    started = datetime.now().astimezone()
    before = fingerprint(root_dir)
    traces = load_traces(manifest, args.root.resolve())
    official = campaign(root_dir, manifest, args.expected_commit, traces)

    focus_runs = {}
    for entry in official["runs"]:
        if entry["condition"] not in focus or not entry["selected"]:
            continue
        sel = {**entry["selected"], "repetition": entry["repetition"]}
        fr = focus_run(
            sel,
            manifest["_by_id"][entry["condition"]],
            manifest,
            args.bootstrap,
            args.seed,
            args.block_seconds,
        )
        fr["client_minus_server_tpot_ms"] = derived_gap(fr)
        focus_runs.setdefault(entry["condition"], []).append(fr)
    for runs in focus_runs.values():
        runs.sort(key=lambda r: r["repetition"])
    rows = uncertainty(
        official, manifest, args.bootstrap, args.seed, args.block_seconds
    )

    after = fingerprint(root_dir)
    changed = sorted(
        k for k in before.keys() | after.keys() if before.get(k) != after.get(k)
    )
    ctx = {
        "campaign": manifest["campaign"],
        "expected_commit": args.expected_commit,
        "focus": focus,
        "bootstrap": args.bootstrap,
        "block_s": args.block_seconds,
        "seed": args.seed,
        "generated": {
            "started": started.isoformat(),
            "finished": datetime.now().astimezone().isoformat(),
        },
        "read_only": {"campaign_unchanged": not changed, "changed_files": changed},
        "runs_selected": official["runs_selected"],
        "runs_expected": official["runs_expected"],
        "definitions": {
            "client_tpot": "(last text chunk - first text chunk) / (output "
            "tokens - 1), client clock. The divisor is 15 for 16 tokens, but "
            "fewer intervals may be observed when chunks carry several tokens "
            "or empty text; chunk counts are not recorded",
            "decode_concurrency_client": "requests between their first token "
            "and completion on the client clock; a proxy for decode batch size",
            "client_minus_server_tpot_ms": "derived: client TPOT mean minus "
            "decode-worker request_time_per_output_token mean; populations and "
            "clocks differ, so it is approximate",
            "bootstrap_se": "SD of the statistic over resamples of one run; "
            "within-run sampling error only. Schemes: request (assumes "
            "independent requests), user_cluster (resamples whole users), "
            "time_block (resamples fixed arrival-time blocks)",
            "sd_over_se_95_range_n3": list(SD_RATIO_95),
            "sd_over_se_range_assumptions": "independent runs, normal "
            "statistic, true SD equal to the within-run SE; exploratory "
            "screen, not a test",
            "decode_concurrency_per_request": "mean number of requests in "
            "decode during a request's own decode window, itself included",
        },
        "uncertainty": rows,
        "focus_runs": focus_runs,
    }
    out.mkdir(parents=True)
    write_text(out / "tpot-investigation.json", json.dumps(ctx, indent=2) + "\n")
    write_csv(out / "tpot_uncertainty.csv", rows)
    write_csv(
        out / "tpot_runs.csv",
        [
            {
                "condition": cid,
                "run_id": r["run_id"],
                "repetition": r["repetition"],
                "job_id": r["job_id"],
                "position_in_job": r["position_in_job"],
                **{f"tpot_{k}_ms": v for k, v in r["client_tpot_ms"].items()},
                **{
                    f"tpot_{k}_se_{b}_ms": v
                    for b, ses in r["client_tpot_bootstrap_se_ms"].items()
                    for k, v in ses.items()
                },
                "users": r["bootstrap_groups"]["users"],
                "time_blocks": r["bootstrap_groups"]["time_blocks"],
                "requests_above_2x_median": r["requests_above_2x_median"],
                "decode_concurrency_time_weighted": r["decode_concurrency_client"][
                    "time_weighted_mean"
                ],
                "spearman_tpot_vs_concurrency": r["tpot_vs_concurrency"]["spearman"],
                "client_minus_server_tpot_ms": r["client_minus_server_tpot_ms"],
                **{
                    f"decode_{k}": v
                    for k, v in r["workers"]["decode"].items()
                    if not isinstance(v, dict)
                },
            }
            for cid, runs in focus_runs.items()
            for r in runs
        ],
    )
    write_csv(
        out / "tpot_outliers.csv",
        [
            {"condition": cid, "repetition": r["repetition"], "rank": k + 1, **o}
            for cid, runs in focus_runs.items()
            for r in runs
            for k, o in enumerate(r["outliers"])
        ],
    )
    write_csv(
        out / "tpot_drift.csv",
        [
            {"condition": cid, "repetition": r["repetition"], **d}
            for cid, runs in focus_runs.items()
            for r in runs
            for d in r["drift_by_arrival_decile"]
        ],
    )
    write_text(out / "report.md", report(ctx))
    print(f"Wrote {out}")
    if changed:
        print(f"Campaign files changed during the analysis: {changed[:5]}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
