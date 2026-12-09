#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Summarize recorded B0 diagnostics without modifying benchmark results."""

import argparse
import csv
import json
import math
import shlex
from pathlib import Path
from statistics import mean

import regex as re

LOG = re.compile(
    r"Running: (\d+) reqs, Waiting: (\d+) reqs.*?"
    r"GPU KV cache usage: ([\d.]+)%"
)
FETCH = re.compile(
    r"KV fetch: (\d+) waiting to start, (\d+) in progress, "
    r"(\d+) completed waiting"
)
PATTERN = re.compile(r"^(wl[12])-qps([\d.]+)-seed(\d+)$")
SAMPLE = re.compile(r"^([^\s{]+)(?:\{(.*)\})?\s+(\S+)(?:\s+\S+)?$")


def stats(values):
    return {
        "n": len(values),
        "mean": mean(values) if values else None,
        "max": max(values) if values else None,
    }


def metrics(path):
    values = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        match = SAMPLE.fullmatch(line)
        if match:
            name, labels, raw = match.groups()
            try:
                value = float(raw)
            except ValueError:
                continue
            if math.isfinite(value):
                values[(name, labels or "")] = value
    return values


def delta(before, after, name):
    keys = {key for key in after if key[0] == "vllm:" + name}
    if not keys or any(key not in after for key in before if key[0] == "vllm:" + name):
        return None
    # Newly created label series start from zero in the same worker lifetime.
    changes = [after[key] - before.get(key, 0) for key in keys]
    return sum(changes) if all(x >= 0 for x in changes) else None


def ratio(n, d):
    return n / d if n is not None and d is not None and d > 0 else None


def worker(path, role, limit):
    rows = []
    fetch = []
    for line in (path / f"{role}.log").read_text().splitlines():
        match = LOG.search(line)
        if match:
            rows.append(tuple(map(float, match.groups())))
            f = FETCH.search(line)
            if f:
                fetch.append(tuple(map(int, f.groups())))
    before = metrics(path / f"{role}-metrics-before.txt")
    after = metrics(path / f"{role}-metrics-after.txt")

    def diff(name):
        return delta(before, after, name)

    result = {
        "running": stats([r[0] for r in rows]),
        "waiting": stats([r[1] for r in rows]),
        "kv_pct": stats([r[2] for r in rows]),
        "samples_at_sequence_limit": sum(r[0] >= limit for r in rows),
        "samples_kv_ge_90pct": sum(r[2] >= 90 for r in rows),
        "kv_fetch_explicit_samples": len(fetch),
        "kv_fetch_waiting_to_start": stats([r[0] for r in fetch]),
        "kv_fetch_in_progress": stats([r[1] for r in fetch]),
        "preemptions": diff("num_preemptions_total"),
        "local_prefix_hit_ratio": ratio(
            diff("prefix_cache_hits_total"), diff("prefix_cache_queries_total")
        ),
        "external_prefix_hit_ratio": ratio(
            diff("external_prefix_cache_hits_total"),
            diff("external_prefix_cache_queries_total"),
        ),
        "nixl_transfers": diff("nixl_xfer_time_seconds_count"),
        "nixl_bytes": diff("nixl_bytes_transferred_sum"),
        "nixl_failed": diff("nixl_num_failed_transfers_total"),
        "nixl_expired": diff("nixl_num_kv_expired_reqs_total"),
        "nixl_late_notifications": diff("nixl_num_notifications_after_expiry_total"),
    }
    for name in (
        "nixl_xfer_time_seconds",
        "request_queue_time_seconds",
        "request_prefill_time_seconds",
        "request_decode_time_seconds",
        "iteration_tokens_total",
    ):
        result[name + "_mean"] = ratio(diff(name + "_sum"), diff(name + "_count"))
    return result


def config(path):
    result = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            parts = shlex.split(value)
            result[key] = " ".join(parts)
    return result


def gpu_samples(path):
    grouped = {}
    with path.open(newline="") as file:
        for row in csv.reader(file, skipinitialspace=True):
            if len(row) != 4 or row[0].startswith("timestamp"):
                continue
            try:
                mem = float(row[2].split()[0])
                util = float(row[3].split()[0])
            except (ValueError, IndexError):
                continue
            grouped.setdefault(row[1].strip(), []).append((mem, util))
    return {
        uuid: {
            "memory_mib": stats([v[0] for v in rows]),
            "util_pct": stats([v[1] for v in rows]),
        }
        for uuid, rows in grouped.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results = []
    seen = set()
    for root in sorted(args.results_root.glob("b0-cal-*-*.pbs101")):
        if not (root / "config.env").exists():
            continue
        cfg = config(root / "config.env")
        for path in sorted(root.iterdir()):
            match = PATTERN.fullmatch(path.name)
            if not match or not (path / "FINISHED").exists():
                continue
            if path.name in seen:
                raise ValueError(f"Duplicate condition: {path.name}")
            seen.add(path.name)
            gpu = gpu_samples(path / "gpu-samples.csv")
            row = {
                "condition": path.name,
                "source": str(root),
                "config": cfg,
                "gpu_by_uuid": gpu,
            }
            for role in ("prefill", "decode"):
                data = worker(path, role, int(cfg["MAX_NUM_SEQS"]))
                uuid = cfg.get(role.upper() + "_GPU")
                data["gpu_uuid"] = uuid
                data["gpu"] = gpu.get(uuid)
                row[role] = data
            raw = json.loads((path / "result.json").read_text())
            row["benchmark"] = {
                k: raw.get(k)
                for k in (
                    "total_requests",
                    "successful_requests",
                    "failed_requests",
                    "duration",
                )
            }
            results.append(row)
    if not results:
        raise ValueError("No completed conditions found")
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(
        "Condition | Role | GPU mean% | Waiting mean | "
        "Waiting max | Running max | KV max% | Preemptions"
    )
    for row in results:
        for role in ("prefill", "decode"):
            d = row[role]
            util = d["gpu"]["util_pct"]["mean"] if d["gpu"] else None
            print(
                row["condition"],
                role,
                util,
                d["waiting"]["mean"],
                d["waiting"]["max"],
                d["running"]["max"],
                d["kv_pct"]["max"],
                d["preemptions"],
                sep=" | ",
            )
    print(f"Analyzed {len(results)} conditions; saved {args.output}")


if __name__ == "__main__":
    main()
