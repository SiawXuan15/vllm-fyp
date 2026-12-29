# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Frozen run plans for the E1 mixed-mode pilot and diagnostic jobs.

Standard library only. Subcommands:

``generate``  write a plan from the official B0 manifest (never overwrites)
``verify``    check a plan against the manifest and print its runs as TSV
              (position, arm, condition, workload, trace, requests)
``estimate``  walltime estimate from the actual B0 attempt timestamps

Arms (fixed here, not configurable at run time):

``b0``            compiled B0 anchor, launched with B0's own serve-b0.sh
``e1-off``        E1 checkout, eager prefill + compiled decode, chunk size 0
``e1-on``         as e1-off with chunk size 4096 on the prefill worker
``e1-on-probe``   as e1-on with the correctness probe on the prefill worker;
                  diagnostic only, never a timed performance arm

The pilot uses four frozen conditions and orders the three timed arms inside
each condition block so that e1-off precedes e1-on in exactly half of the
blocks and every arm takes every position at least once. Condition order and
the choice among balanced arm orders come from the plan seed.
"""

import argparse
import hashlib
import itertools
import json
import random
import sys
from datetime import datetime
from pathlib import Path

CHUNK = 4096
BATCH = 8192


def _arm(launcher: str, exec_mode: str, chunk: int, probe: bool) -> dict:
    return {
        "launcher": launcher,
        "exec_mode": exec_mode,
        "chunk": chunk,
        "probe": probe,
    }


ARMS = {
    "b0": _arm("serve-b0", "compiled", 0, False),
    "e1-off": _arm("serve-e1", "mixed", 0, False),
    "e1-on": _arm("serve-e1", "mixed", CHUNK, False),
    "e1-on-probe": _arm("serve-e1", "mixed", CHUNK, True),
}
TIMED_ARMS = ("b0", "e1-off", "e1-on")
PILOT_CONDITIONS = ("wl1-x1", "wl1-x2", "wl1-x4", "wl2-x2")
MEMORY_ARMS = ("b0", "e1-off", "e1-on")
MEMORY_REPEATS = 2


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def balanced_block_orders(n_blocks: int) -> list[tuple[tuple[str, ...], ...]]:
    """Arm orders for n blocks: off/on precedence balanced, all positions seen."""
    perms = list(itertools.permutations(TIMED_ARMS))
    valid = []
    for combo in itertools.product(perms, repeat=n_blocks):
        off_first = sum(p.index("e1-off") < p.index("e1-on") for p in combo)
        if 2 * off_first != n_blocks:
            continue
        if all(
            {p[i] for p in combo} == set(TIMED_ARMS) for i in range(len(TIMED_ARMS))
        ):
            valid.append(combo)
    return valid


def generate(manifest_path: Path, kind: str, seed: int) -> dict:
    manifest = json.loads(manifest_path.read_text())
    by_id = {c["id"]: c for c in manifest["conditions"]}
    rng = random.Random(seed)
    conditions = list(PILOT_CONDITIONS)
    missing = [c for c in conditions if c not in by_id]
    if missing:
        raise SystemExit(f"Conditions not in the manifest: {missing}")
    rng.shuffle(conditions)
    runs = []
    if kind == "pilot":
        orders = rng.choice(balanced_block_orders(len(conditions)))
        for cid, arms in zip(conditions, orders):
            runs += [{"type": "benchmark", "arm": a, "condition": cid} for a in arms]
    else:
        for _ in range(MEMORY_REPEATS):
            arms = list(MEMORY_ARMS)
            rng.shuffle(arms)
            runs += [{"type": "memory", "arm": a, "condition": None} for a in arms]
        runs += [
            {"type": "activation", "arm": "e1-on-probe", "condition": c}
            for c in conditions
        ]
    for i, run in enumerate(runs, start=1):
        run["position"] = i
    return {
        "plan": f"e1-{kind}-v1",
        "kind": kind,
        "seed": seed,
        "repetition_label": kind,
        "manifest_campaign": manifest["campaign"],
        "manifest_sha256": sha256(manifest_path),
        "chunk_size": CHUNK,
        "max_num_batched_tokens": BATCH,
        "arms": {a: ARMS[a] for a in sorted({r["arm"] for r in runs})},
        "runs": runs,
    }


def verify(plan: dict, manifest_path: Path) -> list[str]:
    """Problems that make the plan unusable with this manifest."""
    manifest = json.loads(manifest_path.read_text())
    by_id = {c["id"]: c for c in manifest["conditions"]}
    problems = []
    if plan.get("manifest_sha256") != sha256(manifest_path):
        problems.append("plan was generated from a different manifest")
    if plan.get("chunk_size") != CHUNK or plan.get("max_num_batched_tokens") != BATCH:
        problems.append("plan chunk size or token budget differs from the frozen E1")
    if plan.get("kind") not in ("pilot", "diagnostic"):
        problems.append(f"unknown plan kind {plan.get('kind')!r}")
    if plan.get("repetition_label") in manifest["repetitions"]:
        problems.append("plan repetition label collides with an official repetition")
    for arm, spec in plan.get("arms", {}).items():
        if ARMS.get(arm) != spec:
            problems.append(f"arm {arm} differs from the fixed definition")
    positions = [r["position"] for r in plan.get("runs", [])]
    if positions != list(range(1, len(positions) + 1)):
        problems.append("run positions are not 1..N")
    for r in plan.get("runs", []):
        if r["arm"] not in plan.get("arms", {}):
            problems.append(f"run {r['position']}: undefined arm {r['arm']}")
        if r["type"] != "memory" and r["condition"] not in by_id:
            problems.append(f"run {r['position']}: unknown condition {r['condition']}")
        if plan.get("kind") == "pilot" and (
            r["type"] != "benchmark" or ARMS.get(r["arm"], {}).get("probe")
        ):
            problems.append(f"run {r['position']}: pilot runs are untimed or probed")
        if r["type"] == "activation" and not ARMS.get(r["arm"], {}).get("probe"):
            problems.append(f"run {r['position']}: activation run without the probe")
    return problems


def plan_rows(plan: dict, manifest_path: Path) -> list[list[str]]:
    by_id = {c["id"]: c for c in json.loads(manifest_path.read_text())["conditions"]}
    rows = []
    for r in plan["runs"]:
        c = by_id.get(r["condition"]) or {}
        rows.append(
            [
                str(r["position"]),
                r["type"],
                r["arm"],
                r["condition"] or "-",
                c.get("workload", "-"),
                c.get("trace", "-"),
                str(c.get("requests", "-")),
            ]
        )
    return rows


# ---------------------------------------------------------------- estimate


def _time(path: Path) -> datetime | None:
    try:
        return datetime.fromisoformat(path.read_text().strip())
    except (OSError, ValueError):
        return None


def b0_timings(campaign: Path) -> dict:
    """Per-condition wall seconds of finished B0 attempts, and job overheads."""
    per_condition: dict[str, list[float]] = {}
    for attempt in sorted(campaign.glob("runs/*/attempt-*")):
        start = _time(attempt / "started-at.txt")
        end = _time(attempt / "finished-at.txt")
        meta = attempt / "attempt.json"
        if not (start and end and meta.exists() and (attempt / "FINISHED").exists()):
            continue
        cond = json.loads(meta.read_text())["condition"]
        per_condition.setdefault(cond, []).append((end - start).total_seconds())
    jobs = []
    for job in sorted(campaign.glob("jobs/*")):
        host = job / "host.txt"
        end = _time(job / "finished-at.txt")
        start = None
        if host.exists():
            for line in host.read_text().splitlines():
                if line.startswith("started="):
                    start = datetime.fromisoformat(line.split("=", 1)[1])
        if start and end:
            jobs.append({"job": job.name, "seconds": (end - start).total_seconds()})
    return {"per_condition": per_condition, "jobs": jobs}


def estimate(plan: dict, manifest_path: Path, campaign: Path, args) -> dict:
    t = b0_timings(campaign)
    per = {c: max(v) for c, v in t["per_condition"].items()}
    total, rows, missing = 0.0, [], []
    for r in plan["runs"]:
        if r["type"] == "memory":
            seconds = args.memory_seconds
        elif r["condition"] in per:
            seconds = per[r["condition"]]
            if r["arm"] != "b0":
                seconds *= args.e1_factor
        else:
            missing.append(r["condition"])
            seconds = None
        rows.append({**r, "estimated_s": seconds})
        total += seconds or 0.0
    run_sum = sum(sum(v) for v in t["per_condition"].values())
    job_sum = sum(j["seconds"] for j in t["jobs"])
    overhead = (job_sum - run_sum) / len(t["jobs"]) if t["jobs"] else None
    job_total = total + (overhead or args.job_overhead_seconds)
    return {
        "source": str(campaign),
        "b0_attempts_per_condition": {c: len(v) for c, v in t["per_condition"].items()},
        "b0_max_wall_s_per_condition": per,
        "b0_mean_wall_s_per_condition": {
            c: sum(v) / len(v) for c, v in t["per_condition"].items()
        },
        "b0_job_wall_s": t["jobs"],
        "job_overhead_s": overhead,
        "e1_factor": args.e1_factor,
        "memory_session_s": args.memory_seconds,
        "runs": rows,
        "conditions_without_b0_timing": sorted(set(missing)),
        "estimated_job_s": job_total if not missing else None,
        "walltime_limit_s": args.walltime_seconds,
        "fits_with_margin": (
            not missing and job_total * args.margin <= args.walltime_seconds
        ),
        "margin": args.margin,
        "gpu_hours_if_charged_by_use": job_total * 2 / 3600 if not missing else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--manifest", type=Path, required=True)
    g.add_argument("--kind", choices=("pilot", "diagnostic"), required=True)
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--output", type=Path, required=True)
    v = sub.add_parser("verify")
    v.add_argument("--manifest", type=Path, required=True)
    v.add_argument("--plan", type=Path, required=True)
    e = sub.add_parser("estimate")
    e.add_argument("--manifest", type=Path, required=True)
    e.add_argument("--plan", type=Path, required=True)
    e.add_argument("--b0-campaign", type=Path, required=True)
    e.add_argument("--e1-factor", type=float, default=1.25)
    e.add_argument("--memory-seconds", type=float, default=240.0)
    e.add_argument("--job-overhead-seconds", type=float, default=600.0)
    e.add_argument("--walltime-seconds", type=float, default=3 * 3600)
    e.add_argument("--margin", type=float, default=1.5)
    args = parser.parse_args()

    if args.cmd == "generate":
        plan = generate(args.manifest, args.kind, args.seed)
        with args.output.open("x") as f:
            json.dump(plan, f, indent=2)
            f.write("\n")
        print(f"Wrote {args.output}")
        return
    plan = json.loads(args.plan.read_text())
    problems = verify(plan, args.manifest)
    if problems:
        raise SystemExit("Plan rejected: " + "; ".join(problems))
    if args.cmd == "verify":
        for row in plan_rows(plan, args.manifest):
            print("\t".join(row))
        return
    print(json.dumps(estimate(plan, args.manifest, args.b0_campaign, args), indent=2))


if __name__ == "__main__":
    sys.exit(main())
