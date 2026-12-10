#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Freeze the official B0 benchmark conditions from the saturation summary.

Writes the 12 timed arrival traces (WL1/WL2 x 0.25x-4x, seed 0), their
SHA-256 checksums and the campaign manifest. QPS values are the unrounded
``benchmark_qps`` floats of the authoritative saturation summary. Nothing is
overwritten: an existing trace is kept only if it is byte-identical. ``--verify``
regenerates everything in memory and compares it byte for byte with the
committed files.

The manifest deliberately contains no hash of the commit that will contain
it; the expected campaign commit is supplied at job submission.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from request_arrivals import generate_arrivals

WORKLOADS_DIR = Path(__file__).resolve().parent
ROOT = WORKLOADS_DIR.parent

# v2: research proxy with keepalive_expiry=2.0. The pre-fix campaign
# (b0-official-seed0, schema 1) is preserved in git history at 87d007ab69.
CAMPAIGN = "b0-official-seed0-v2"
SCHEMA_VERSION = 2
SEED = 0
OUTPUT_LEN = 16
WARMUP = {
    "prompt": "Explain the properties of a triangle.",
    "max_tokens": 128,
    "temperature": 0,
    "ignore_eos": True,
    "stream": False,
}
LOAD_FACTORS = (0.25, 0.5, 1, 2, 3, 4)
WORKLOADS = ("wl1", "wl2")
REPETITIONS = ("rep1", "rep2", "rep3")
# Run-order seeds per repetition: a namespace separate from the arrival seed.
ORDER_SEEDS = {"rep1": 1, "rep2": 2, "rep3": 3}
B0_CONFIG = {
    "baseline_commit": "b2e178eaa94bcdd5f0f5e88dec7eb65df1587cc0",
    "dtype": "bfloat16",
    "max_model_len": 65536,
    "max_num_batched_tokens": 8192,
    "prefill_max_num_seqs": 64,
    "decode_max_num_seqs": 64,
    "gpu_memory_utilization": "0.90",
    "execution_mode": "vLLM default compilation and CUDA graphs (no --enforce-eager)",
    "prefix_caching": True,
    "chunked_prefill": True,
    "scheduling_policy": "fcfs",
    "kv_connector": "NixlConnector",
    "proxy": "proxy/research_proxy.py",
    "proxy_keepalive_expiry_s": 2.0,
    "server_keepalive_timeout_s": 5,
}
CODE_FILES = (
    "workloads/request_arrivals.py",
    "workloads/benchmark_pdd.py",
    "proxy/research_proxy.py",
    "scripts/serve-b0.sh",
)
TRACE_DIR = "workloads/official-traces"
MANIFEST = "configs/official-conditions.json"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def condition_id(workload, factor):
    return f"{workload}-x{factor:g}"


def trace_bytes(arrivals):
    return (json.dumps(arrivals, indent=2) + "\n").encode()


def dataset_checksums(root):
    expected = {}
    for line in (
        (root / "workloads" / "dataset_checksums.sha256").read_text().splitlines()
    ):
        if line.strip():
            digest, name = line.split(maxsplit=1)
            expected[Path(name.strip()).stem] = digest
    return expected


def load_summary(path):
    data = path.read_bytes()
    summary = json.loads(data)
    errors = []
    if summary.get("complete") is not True:
        errors.append("summary is not complete")
    if summary.get("seed") != SEED:
        errors.append(f"summary seed {summary.get('seed')} != {SEED}")
    if summary.get("expected_output_len") != OUTPUT_LEN:
        errors.append(f"summary output length != {OUTPUT_LEN}")
    for workload in WORKLOADS:
        w = summary.get("workloads", {}).get(workload)
        if w is None or w.get("reference_qps") is None:
            errors.append(f"{workload}: no reference QPS")
            continue
        grid = w.get("benchmark_qps") or {}
        if set(grid) != {f"{f:g}x" for f in LOAD_FACTORS}:
            errors.append(f"{workload}: unexpected load factors {sorted(grid)}")
            continue
        for f in LOAD_FACTORS:
            # analyze_saturation.py computes each grid value as reference * f.
            if grid[f"{f:g}x"] != w["reference_qps"] * f:
                errors.append(f"{workload} {f:g}x is not reference_qps * {f:g}")
    if errors:
        raise SystemExit("Invalid saturation summary: " + "; ".join(errors))
    return summary, sha256_bytes(data)


def build(root, summary_path):
    """Return (manifest, {relative trace path: bytes}) without writing."""
    summary, summary_sha = load_summary(summary_path)
    checksums = dataset_checksums(root)
    datasets = {}
    for workload in WORKLOADS:
        path = root / "workloads" / "generated" / f"{workload}.json"
        digest = sha256_file(path)
        if digest != checksums.get(workload):
            raise SystemExit(f"{path} does not match dataset_checksums.sha256")
        datasets[workload] = (json.loads(path.read_text()), digest)

    conditions = []
    traces = {}
    for workload in WORKLOADS:
        dataset, digest = datasets[workload]
        stats = summary["workloads"][workload]
        for factor in LOAD_FACTORS:
            qps = stats["benchmark_qps"][f"{factor:g}x"]
            arrivals = generate_arrivals(dataset, qps, seed=SEED)
            data = trace_bytes(arrivals)
            cid = condition_id(workload, factor)
            rel = f"{TRACE_DIR}/{cid}-seed{SEED}.json"
            traces[rel] = data
            times = [a["arrival_time"] for a in arrivals]
            span = times[-1] - times[0]
            conditions.append(
                {
                    "id": cid,
                    "workload": workload,
                    "load_factor": factor,
                    "load_label": f"{factor:g}x",
                    "offered_qps": qps,
                    "requests": len(arrivals),
                    "trace": rel,
                    "trace_sha256": sha256_bytes(data),
                    "trace_span_s": span,
                    "trace_realized_qps": (len(times) - 1) / span if span > 0 else None,
                }
            )

    ids = [c["id"] for c in conditions]
    run_order = {}
    for rep in REPETITIONS:
        order = list(ids)
        random.Random(ORDER_SEEDS[rep]).shuffle(order)
        run_order[rep] = {"order_seed": ORDER_SEEDS[rep], "conditions": order}

    source = {
        "saturation_summary": str(summary_path),
        "saturation_summary_sha256": summary_sha,
        "reference_qps": {
            w: summary["workloads"][w]["reference_qps"] for w in WORKLOADS
        },
        "saturation_throughput_req_s": {
            w: summary["workloads"][w]["throughput_req_s"] for w in WORKLOADS
        },
    }

    manifest = {
        "campaign": CAMPAIGN,
        "schema_version": SCHEMA_VERSION,
        "description": (
            "Official B0 benchmark: WL1/WL2 x 6 load factors x 3 repetitions. "
            "Offered QPS = B0 saturated throughput x load factor, shared by "
            "B0, E1, E2 and E3. Proxy: upstream toy proxy with HTTPX "
            "keepalive_expiry=2.0 s (below the 5 s server keep-alive). The "
            "expected campaign commit is supplied at submission, not stored here."
        ),
        "seed": SEED,
        "output_len": OUTPUT_LEN,
        "warmup": WARMUP,
        "load_factors": list(LOAD_FACTORS),
        "repetitions": list(REPETITIONS),
        "run_order": run_order,
        "b0_config": B0_CONFIG,
        "datasets": {
            w: {"sha256": datasets[w][1], "requests": len(datasets[w][0])}
            for w in WORKLOADS
        },
        "code_sha256": {rel: sha256_file(root / rel) for rel in CODE_FILES},
        "source": source,
        "conditions": conditions,
    }
    return manifest, traces


def manifest_bytes(manifest):
    return (json.dumps(manifest, indent=2) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saturation-summary", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    manifest, traces = build(root, args.saturation_summary.resolve())
    manifest_path = root / MANIFEST
    sums = "".join(
        f"{c['trace_sha256']}  {Path(c['trace']).name}\n"
        for c in manifest["conditions"]
    )
    outputs = {
        **{rel: data for rel, data in traces.items()},
        f"{TRACE_DIR}/SHA256SUMS": sums.encode(),
    }

    if args.verify:
        problems = []
        on_disk = (
            json.loads(manifest_path.read_text()) if manifest_path.exists() else None
        )
        if on_disk is None:
            problems.append(f"missing {MANIFEST}")
        else:
            # The summary path may differ between machines; compare content.
            for m in (on_disk, manifest):
                m["source"].pop("saturation_summary", None)
            if on_disk != manifest:
                problems.append(f"{MANIFEST} differs from regenerated manifest")
        for rel, data in outputs.items():
            path = root / rel
            if not path.exists():
                problems.append(f"missing {rel}")
            elif path.read_bytes() != data:
                problems.append(f"{rel} differs from regenerated content")
        if problems:
            print("VERIFY FAILED")
            for p in problems:
                print(f"  {p}")
            sys.exit(1)
        print(f"VERIFY OK: manifest and {len(traces)} traces reproduce byte for byte")
        return

    # Existing traces are reused only if byte-identical; nothing is overwritten.
    existing = [rel for rel in outputs if (root / rel).exists()]
    conflicts = [rel for rel in existing if (root / rel).read_bytes() != outputs[rel]]
    if (root / MANIFEST).exists():
        conflicts.append(MANIFEST)
    if conflicts:
        raise SystemExit(f"Refusing to overwrite: {', '.join(conflicts)}")
    (root / TRACE_DIR).mkdir(parents=True, exist_ok=True)
    for rel, data in outputs.items():
        if rel not in existing:
            with open(root / rel, "xb") as f:
                f.write(data)
    if existing:
        print(f"Kept {len(existing)} existing byte-identical trace files")
    with open(manifest_path, "xb") as f:
        f.write(manifest_bytes(manifest))
    for c in manifest["conditions"]:
        print(
            f"{c['id']:<9} offered={c['offered_qps']!r} "
            f"realized_trace={c['trace_realized_qps']:.6g} n={c['requests']} "
            f"sha256={c['trace_sha256'][:16]}"
        )
    for rep, order in manifest["run_order"].items():
        print(f"{rep} order: {' '.join(order['conditions'])}")
    print(f"Wrote {MANIFEST}, {len(traces)} traces and {TRACE_DIR}/SHA256SUMS")


if __name__ == "__main__":
    main()
