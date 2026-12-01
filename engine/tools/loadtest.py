#!/usr/bin/env python3
"""Closed-loop HTTP load test for the transcription server.

  python loadtest.py --url http://127.0.0.1:8080/v1/transcribe --manifest data/gs2_bench/manifest.jsonl \
      --concurrency 8 --requests 800 --out load_c8.json
  python loadtest.py --url http://127.0.0.1:8000 --triton transducer --manifest ... (Triton, KServe v2 binary protocol)

Each of `concurrency` clients sends requests back-to-back (a new one as soon as the previous
answer arrives) over the utterances in the manifest, round-robin. Reports req/min, audio-seconds
per second, and latency percentiles (client-side, includes HTTP). Optionally scores CER.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parent))

TRITON = None  # model name when talking to a Triton server (KServe v2 protocol) instead of typhoon-asr-edge-server
API_KEY = None  # --key: Bearer token for typhoon-asr-edge-server
KEYWORDS = None  # --keywords: the same keyword list on every request (models with a CTC head)


def with_keywords(url):
    if not KEYWORDS:
        return url
    import urllib.parse
    return url + ("&" if "?" in url else "?") + "keywords=" + urllib.parse.quote(KEYWORDS)


def build_request(url, data):
    """(url, body, headers) for one WAV; Triton mode wraps the bytes in a KServe v2 binary request."""
    if not TRITON:
        return with_keywords(url), data, {"Content-Type": "audio/wav", **({"Authorization": f"Bearer {API_KEY}"} if API_KEY else {})}
    hdr = json.dumps({"inputs": [{"name": "WAV", "shape": [1, 1], "datatype": "BYTES",
                                  "parameters": {"binary_data_size": len(data) + 4}}],
                      "outputs": [{"name": "TEXT", "parameters": {"binary_data": False}},
                                  {"name": "TIMING", "parameters": {"binary_data": False}}]}).encode()
    body = hdr + len(data).to_bytes(4, "little") + data
    return url.rstrip("/") + f"/v2/models/{TRITON}/infer", body, {"Content-Type": "application/octet-stream",
                                                                    "Inference-Header-Content-Length": str(len(hdr))}


def parse_body(raw):
    try:
        body = json.loads(raw)
    except Exception:  # noqa: BLE001
        return {"error": raw[:200].decode(errors="replace")}
    if not TRITON:
        return body
    outs = {o["name"]: o["data"][0] for o in body.get("outputs", [])}
    tm = json.loads(outs["TIMING"]) if outs.get("TIMING") else None
    r = {"text": outs.get("TEXT", ""), "timing_ms": tm}
    if "error" in body:
        r["error"] = body["error"]
    return r


async def post(session, url, data):
    u, body, headers = build_request(url, data)
    async with session.post(u, data=body, headers=headers) as resp:
        return parse_body(await resp.read()), resp.status == 200


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def client(cid, session, url, items, results, start_idx, n_each):
    for i in range(n_each):
        r = items[(start_idx + i) % len(items)]
        data = open(r["audio_filepath"], "rb").read()
        t0 = time.perf_counter()
        try:
            body, ok = await post(session, url, data)
        except Exception as e:  # noqa: BLE001
            body, ok = {"error": str(e)}, False
        t1 = time.perf_counter()
        results.append({"client": cid, "id": r.get("id"), "duration": r["duration"], "ref": r["text"],
                        "hyp": body.get("text", ""), "ok": ok, "latency_s": t1 - t0, "start": t0, "end": t1,
                        "server_ms": body.get("timing_ms")})


async def one_request(session, url, r, results, cid):
    data = open(r["audio_filepath"], "rb").read()
    t0 = time.perf_counter()
    try:
        body, ok = await post(session, url, data)
    except Exception as e:  # noqa: BLE001
        body, ok = {"error": str(e)}, False
    t1 = time.perf_counter()
    results.append({"client": cid, "id": r.get("id"), "duration": r["duration"], "ref": r["text"],
                    "hyp": body.get("text", ""), "ok": ok, "latency_s": t1 - t0, "start": t0, "end": t1,
                    "server_ms": body.get("timing_ms")})


async def open_loop(session, url, items, results, rate_per_min, n_requests):
    """Poisson arrivals at `rate_per_min`, unbounded concurrency (like real traffic).

    Arrival times are laid out on the clock (not as a sleep after each send), so the time the
    client spends sending does not lower the rate. Returns the arrival rate actually achieved."""
    import random
    tasks = []
    mean_gap = 60.0 / rate_per_min
    t0 = t_next = time.perf_counter()
    for i in range(n_requests):
        r = items[i % len(items)]
        tasks.append(asyncio.create_task(one_request(session, url, r, results, i)))
        t_next += random.expovariate(1.0 / mean_gap)
        await asyncio.sleep(max(0.0, t_next - time.perf_counter()))
    arrived = time.perf_counter() - t0
    await asyncio.gather(*tasks)
    return n_requests / arrived * 60.0


async def run(args):
    items = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[: args.limit]
    results = []
    n_each = max(1, args.requests // args.concurrency)
    conn = aiohttp.TCPConnector(limit=max(args.concurrency * 2, 256))
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=120)) as session:
        # warmup
        for r in items[:2]:
            await post(session, args.url, open(r["audio_filepath"], "rb").read())
        t0 = time.perf_counter()
        arrival_rate = None
        if args.rate:
            arrival_rate = await open_loop(session, args.url, items, results, args.rate, args.requests)
        else:
            await asyncio.gather(*[client(c, session, args.url, items, results, c * n_each, n_each) for c in range(args.concurrency)])
        wall = time.perf_counter() - t0
    lat = [r["latency_s"] for r in results if r["ok"]]
    audio = sum(r["duration"] for r in results if r["ok"])
    n_ok = len(lat)
    summary = {
        "url": args.url, "mode": "open-loop" if args.rate else "closed-loop", "target_rate_per_min": args.rate,
        "arrival_rate_per_min": arrival_rate,
        "concurrency": None if args.rate else args.concurrency, "requests": len(results), "ok": n_ok,
        "wall_seconds": wall, "req_per_min": n_ok / wall * 60.0, "audio_seconds": audio, "rtfx": audio / wall,
        "latency_s": {"mean": statistics.fmean(lat), "p50": pct(lat, 50), "p90": pct(lat, 90), "p95": pct(lat, 95),
                      "p99": pct(lat, 99), "max": max(lat)},
        "audio_mean_s": audio / max(n_ok, 1),
    }
    sm = [r["server_ms"] for r in results if r["ok"] and r["server_ms"]]
    if sm:
        summary["server_ms_mean"] = {k: statistics.fmean(x[k] for x in sm) for k in sm[0] if isinstance(sm[0][k], (int, float))}
    if TRITON:
        summary["triton_model"] = TRITON
    try:
        from asr_metrics import both_cers  # when run from baseline/ or with the path set up
        c = both_cers([r["ref"] for r in results if r["ok"]], [r["hyp"] for r in results if r["ok"]])
        summary["cer_norm"] = c["cer_norm"]
        summary["cer_raw"] = c["cer_raw"]
    except Exception:  # noqa: BLE001
        pass
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        json.dump({**summary, "results": results}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/transcribe")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--requests", type=int, default=800)
    ap.add_argument("--rate", type=float, default=None, help="open-loop: target requests per minute (Poisson)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--triton", default=None, metavar="MODEL",
                    help="talk to a Triton server (--url http://host:8000) using the KServe v2 protocol, model MODEL")
    ap.add_argument("--key", default=None, help="API key of typhoon-asr-edge-server (Authorization: Bearer)")
    ap.add_argument("--keywords", default=None, help="keyword boosting on every request: comma-separated entries, or @file (one per line)")
    args = ap.parse_args()
    global TRITON, API_KEY, KEYWORDS
    TRITON = args.triton
    API_KEY = args.key
    if args.keywords:
        KEYWORDS = args.keywords if not args.keywords.startswith("@") else ",".join(
            ln.strip() for ln in open(args.keywords[1:], encoding="utf-8") if ln.strip())
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
