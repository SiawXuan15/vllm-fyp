# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E1 full-model PDD correctness client (standard library only).

``build`` freezes every prompt as token IDs, so all sessions send identical
tokens. ``run`` replays a fixed plan of sets against fresh servers and records
generated tokens, top-k logprobs, prompt logprobs, timing and per-set
Prometheus counters. Timing is indicative only.
"""

import argparse
import hashlib
import http.client
import json
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODEL_NAME = "e1-pdd"
TOP_K = 5
SHORT_LENGTHS = (16, 1000, 4095, 4096)
LONG_LENGTHS = (4097, 8192, 8193, 8209, 12305, 16385, 32773)
LONG_OUTPUT_LONG_LENGTHS = (4097, 8209)
BURST_LENGTHS = (512, 768, 1024, 1536, 2048, 1280, 640, 1792)
BURST_SIZE = 64
WARMUP_LENGTHS = (64, 6000)
DIRECT_MAX_PROMPT = 24576
WL2_MIN_USER = 20
REQUEST_TIMEOUT = 1800.0
SETTLE_SECONDS = 2.0


def _connection(url: str, timeout: float):
    parts = urllib.parse.urlsplit(url)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return conn, path


def post_json(url: str, payload: dict, timeout: float = REQUEST_TIMEOUT) -> dict:
    conn, path = _connection(url, timeout)
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        body = resp.read().decode()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {body[:500]}")
        return json.loads(body)
    finally:
        conn.close()


def scrape_metrics(url: str) -> dict[str, float]:
    """Sum every ``vllm:`` sample by metric name over all label sets."""
    conn, path = _connection(url, 60.0)
    try:
        conn.request("GET", path)
        resp = conn.getresponse()
        text = resp.read().decode()
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} from {url}")
    finally:
        conn.close()
    totals: dict[str, float] = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        sample, _, value = line.rpartition(" ")
        name = sample.split("{", 1)[0]
        try:
            totals[name] = totals.get(name, 0.0) + float(value)
        except ValueError:
            continue
    return totals


def tokenize(url: str, text: str, special: bool) -> list[int]:
    out = post_json(
        url,
        {"model": MODEL_NAME, "prompt": text, "add_special_tokens": special},
    )
    return out["tokens"]


def natural_tokens(url: str, docs_root: Path, needed: int) -> tuple[list, list]:
    tokens: list[int] = []
    used: list[str] = []
    for path in sorted(docs_root.rglob("*.md")):
        text = path.read_text(encoding="utf-8", errors="replace")
        used.append(str(path.relative_to(docs_root)))
        for start in range(0, len(text), 16000):
            tokens.extend(tokenize(url, text[start : start + 16000], False))
        if len(tokens) >= needed:
            return tokens[:needed], used
    raise RuntimeError(f"Only {len(tokens)} natural tokens available")


def _request(rid: str, prompt: list[int], max_tokens: int) -> dict:
    return {"id": rid, "prompt": prompt, "max_tokens": max_tokens}


def build_manifest(args) -> dict:
    bos = tokenize(args.tokenize_url, "", True)
    if len(bos) != 1:
        raise RuntimeError(f"Expected a single BOS token, got {bos}")
    lengths = (
        list(WARMUP_LENGTHS)
        + list(SHORT_LENGTHS)
        + list(LONG_LENGTHS)
        + [BURST_LENGTHS[i % len(BURST_LENGTHS)] for i in range(BURST_SIZE)]
    )
    stream, docs = natural_tokens(
        args.tokenize_url, Path(args.docs_root), sum(n - 1 for n in lengths)
    )
    offset = 0

    def natural(n: int) -> list[int]:
        nonlocal offset
        piece = stream[offset : offset + n - 1]
        offset += n - 1
        return bos + piece

    warmup = [
        _request(f"warmup-{n}", natural(n), args.output_len) for n in WARMUP_LENGTHS
    ]
    s1 = [_request(f"S1-{n}", natural(n), args.long_output_len) for n in SHORT_LENGTHS]
    s2 = [
        _request(
            f"S2-{n}",
            natural(n),
            args.long_output_len if n in LONG_OUTPUT_LONG_LENGTHS else args.output_len,
        )
        for n in LONG_LENGTHS
    ]
    s5 = [
        _request(
            f"S5-{i:02d}",
            natural(BURST_LENGTHS[i % len(BURST_LENGTHS)]),
            args.output_len,
        )
        for i in range(BURST_SIZE)
    ]

    wl1 = json.loads(Path(args.wl1).read_text(encoding="utf-8"))
    wl2 = json.loads(Path(args.wl2).read_text(encoding="utf-8"))

    def wl1_prompt(user: int, doc: int) -> list[int]:
        record = wl1[user * 50 + doc]
        return tokenize(args.tokenize_url, record["conversations"][0]["value"], True)

    s3 = [
        _request(
            f"S3-u{u}-d{d}",
            wl1_prompt(u, d),
            args.long_output_len if (u, d) == (0, 0) else args.output_len,
        )
        for u in (0, 1)
        for d in range(4)
    ]
    s3c = [
        _request(f"S3c-u{u}-d{d}", wl1_prompt(u, d), args.output_len)
        for u in (2, 3)
        for d in range(4)
    ]

    candidates = []
    for idx in range(WL2_MIN_USER, len(wl2)):
        ids = tokenize(args.tokenize_url, wl2[idx]["conversations"][0]["value"], True)
        if len(ids) + args.long_output_len <= args.max_model_len:
            candidates.append((len(ids), idx, ids))
    candidates.sort()
    if len(candidates) < 5:
        raise RuntimeError("Too few eligible WL2 records")
    mid = len(candidates) // 2
    seq_pick = [candidates[0], candidates[-1]]
    conc_pick = candidates[mid - 1 : mid + 2]
    s4 = [_request(f"S4-wl2-{i}", ids, args.long_output_len) for _, i, ids in seq_pick]
    s4c = [_request(f"S4c-wl2-{i}", ids, args.output_len) for _, i, ids in conc_pick]

    direct = [
        _request(r["id"].replace("S", "D-S", 1), r["prompt"], 1)
        for r in s1 + s2 + s3[:1] + s4[:1]
        if len(r["prompt"]) <= DIRECT_MAX_PROMPT
    ]
    sets = {
        "warmup": warmup,
        "S1": s1,
        "S2": s2,
        "S3": s3,
        "S3c": s3c,
        "S4": s4,
        "S4c": s4c,
        "S5": s5,
        "D1": direct,
    }
    digest = hashlib.sha256(json.dumps(sets, sort_keys=True).encode()).hexdigest()
    return {
        "version": 1,
        "bos": bos[0],
        "docs_files": len(docs),
        "docs_digest": hashlib.sha256("\n".join(docs).encode()).hexdigest(),
        "output_len": args.output_len,
        "long_output_len": args.long_output_len,
        "max_model_len": args.max_model_len,
        "sets": sets,
        "sha256": digest,
    }


PLANS = {
    "pdd": (
        ("warmup", "seq"),
        ("S1", "seq"),
        ("S2", "seq"),
        ("S3", "seq"),
        ("S3c", "conc"),
        ("S4", "seq"),
        ("S4c", "conc"),
        ("S5", "conc"),
    ),
    "pdd-control": (
        ("warmup", "seq"),
        ("S1", "conc"),
        ("S2", "conc"),
        ("S3", "conc"),
        ("S3c", "conc"),
        ("S4", "conc"),
        ("S4c", "conc"),
        ("S5", "conc"),
    ),
    "direct": (
        ("warmup", "direct-seq"),
        ("D1", "direct-seq"),
        ("D1r", "direct-seq"),
        ("D1c", "direct-pairs"),
    ),
}


def _key_to_id(key: str) -> int:
    return int(key.removeprefix("token_id:"))


def stream_completion(url: str, req: dict) -> dict:
    payload = {
        "model": MODEL_NAME,
        "prompt": req["prompt"],
        "max_tokens": req["max_tokens"],
        "temperature": 0.0,
        "ignore_eos": True,
        "logprobs": TOP_K,
        "stream": True,
        "stream_options": {"include_usage": True},
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }
    out = {
        "id": req["id"],
        "prompt_len": len(req["prompt"]),
        "max_tokens": req["max_tokens"],
        "token_ids": [],
        "logprobs": [],
        "top_logprobs": [],
        "finish_reason": None,
        "prompt_token_ids": None,
        "usage": None,
        "error": None,
    }
    conn, path = _connection(url, REQUEST_TIMEOUT)
    out["t_send"] = time.time()
    try:
        conn.request(
            "POST",
            path,
            body=json.dumps(payload),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        out["http_status"] = resp.status
        if resp.status != 200:
            out["error"] = resp.read().decode()[:2000]
            return out
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                out["done"] = True
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                out["usage"] = chunk["usage"]
            for choice in chunk.get("choices") or []:
                if choice.get("prompt_token_ids") is not None:
                    out["prompt_token_ids"] = choice["prompt_token_ids"]
                ids = choice.get("token_ids") or []
                if ids:
                    now = time.time()
                    out.setdefault("t_first", now)
                    out["t_last"] = now
                    out["token_ids"].extend(ids)
                lp = choice.get("logprobs")
                if lp:
                    out["logprobs"].extend(lp.get("token_logprobs") or [])
                    for top in lp.get("top_logprobs") or []:
                        out["top_logprobs"].append(
                            None
                            if top is None
                            else {str(_key_to_id(k)): v for k, v in top.items()}
                        )
                if choice.get("finish_reason"):
                    out["finish_reason"] = choice["finish_reason"]
    except Exception as e:  # recorded; the analyzer fails the request
        out["error"] = f"{type(e).__name__}: {e}"
    finally:
        out["t_end"] = time.time()
        conn.close()
    return out


def direct_completion(url: str, req: dict) -> dict:
    payload = {
        "model": MODEL_NAME,
        "prompt": req["prompt"],
        "max_tokens": 1,
        "temperature": 0.0,
        "ignore_eos": True,
        "logprobs": TOP_K,
        "prompt_logprobs": TOP_K,
        "return_token_ids": True,
        "return_tokens_as_token_ids": True,
    }
    out = {"id": req["id"], "prompt_len": len(req["prompt"]), "error": None}
    out["t_send"] = time.time()
    try:
        body = post_json(url, payload)
        choice = body["choices"][0]
        out["prompt_token_ids"] = choice.get("prompt_token_ids")
        out["token_ids"] = choice.get("token_ids")
        out["finish_reason"] = choice.get("finish_reason")
        out["usage"] = body.get("usage")
        out["prompt_logprobs"] = [
            None
            if pos is None
            else {str(k): [v["logprob"], v["rank"]] for k, v in pos.items()}
            for pos in choice["prompt_logprobs"]
        ]
        out["http_status"] = 200
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {e}"
    out["t_end"] = time.time()
    return out


def run_set(args, name: str, mode: str, requests: list[dict]) -> dict:
    record = {"name": name, "mode": mode, "metrics_before": {}, "metrics_after": {}}
    for label, url in args.metrics:
        record["metrics_before"][label] = scrape_metrics(url)
    record["t_start"] = time.time()
    if mode == "seq":
        results = [stream_completion(args.url, r) for r in requests]
    elif mode == "conc":
        with ThreadPoolExecutor(max_workers=len(requests)) as pool:
            results = list(pool.map(lambda r: stream_completion(args.url, r), requests))
    elif mode == "direct-seq":
        results = [direct_completion(args.url, r) for r in requests]
    elif mode == "direct-pairs":
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda r: direct_completion(args.url, r), requests))
    else:
        raise ValueError(mode)
    record["t_end"] = time.time()
    time.sleep(SETTLE_SECONDS)
    for label, url in args.metrics:
        record["metrics_after"][label] = scrape_metrics(url)
    for req, res in zip(requests, results):
        if res.get("prompt_token_ids") not in (None, req["prompt"]):
            res["error"] = res["error"] or "echoed prompt_token_ids differ from sent"
            res["prompt_mismatch"] = True
    record["requests"] = results
    return record


def run(args) -> None:
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    body = json.dumps(manifest["sets"], sort_keys=True).encode()
    if hashlib.sha256(body).hexdigest() != manifest["sha256"]:
        raise RuntimeError("Prompt manifest digest mismatch")
    session = {
        "session": args.session,
        "plan": args.plan,
        "manifest_sha256": manifest["sha256"],
        "sets": [],
    }
    out = Path(args.output)
    for name, mode in PLANS[args.plan]:
        requests = manifest["sets"]["D1" if name.startswith("D1") else name]
        session["sets"].append(run_set(args, name, mode, requests))
        out.write_text(json.dumps(session), encoding="utf-8")
        time.sleep(SETTLE_SECONDS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tokenize-url", required=True)
    b.add_argument("--docs-root", required=True)
    b.add_argument("--wl1", required=True)
    b.add_argument("--wl2", required=True)
    b.add_argument("--max-model-len", type=int, required=True)
    b.add_argument("--output-len", type=int, default=32)
    b.add_argument("--long-output-len", type=int, default=128)
    b.add_argument("--output", required=True)
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--plan", choices=sorted(PLANS), required=True)
    r.add_argument("--session", required=True)
    r.add_argument("--url", required=True)
    r.add_argument(
        "--metrics",
        nargs="+",
        default=[],
        metavar="LABEL=URL",
        help="Prometheus endpoints scraped before and after every set",
    )
    r.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "build":
        manifest = build_manifest(args)
        Path(args.output).write_text(json.dumps(manifest), encoding="utf-8")
        print(f"manifest {manifest['sha256']}")
    else:
        args.metrics = [tuple(m.split("=", 1)) for m in args.metrics]
        run(args)


if __name__ == "__main__":
    main()
