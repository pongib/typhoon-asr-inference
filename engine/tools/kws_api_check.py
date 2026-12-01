#!/usr/bin/env python3
"""Keyword boosting through the HTTP API, over thai-contextasr-bench.

For every utterance of the manifest and every condition of the bias lists, POST the wav with the
condition's list as `keywords` and write {"utt_id","condition","text"} lines — the file the
benchmark's scorer reads, and the file `typhoon-asr-edge spot` writes, so the two can be compared
line by line (`--ref`). Also records, per condition, the list size, the hits and the server's
timing (keywords ms, total ms) of every request.

  python kws_api_check.py --url http://127.0.0.1:8080 --model <hybrid-model> \
      --manifest data/contextasr/manifest.jsonl --lists data/contextasr/data/bias_lists.jsonl.gz \
      --conditions none,bias@0,bias@10,bias@50,bias@500,dis@50 --out hyps_api.jsonl --ref hyps_spot.jsonl

The list travels as a form field (multipart) unless --query is given; a 500-entry list is tens of
kilobytes, more than a query string should carry.

A list row may carry `send` next to `entries`: the entries as they are posted (objects with spoken forms),
while `entries` keeps the texts the scorer compares against.

--spoken-from MANIFEST sends every entry that the manifest's entity annotations give other written
forms for (`form_th`, `form_th_alt`: how a Latin-spelled name is written in Thai, homophone
spellings) as {"text": entry, "spoken": [those forms]} — the entry's spoken forms are aligned and the
listed spelling is written — instead of a bare string. Every entry of every list gets them, the
distractors too, so the restraint conditions see the same treatment.
"""
import argparse
import gzip
import json
import statistics
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path


def read_lists(path):
    op = gzip.open if str(path).endswith(".gz") else open
    lists = {}
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                # `send`, when present, is what goes on the wire (entries may be {"text", "spoken"} objects);
                # `entries` stays the scorer's view of the list (the texts)
                lists[(r["utt_id"], r["condition"])] = r.get("send") or r["entries"]
    return lists


def post(url, wav, model, keywords, tau, key, multipart):
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    if multipart:
        boundary = "----typhoonkws"
        parts = []

        def field(name, value, filename=None, ctype=None):
            h = f'Content-Disposition: form-data; name="{name}"' + (f'; filename="{filename}"' if filename else "")
            if ctype:
                h += f"\r\nContent-Type: {ctype}"
            parts.append(f"--{boundary}\r\n{h}\r\n\r\n".encode() + (value if isinstance(value, bytes) else value.encode()) + b"\r\n")

        field("model", model)
        if keywords is not None:
            field("keywords", json.dumps(keywords, ensure_ascii=False))
        if tau is not None:
            field("tau", str(tau))
        field("file", wav, "a.wav", "audio/wav")
        body = b"".join(parts) + f"--{boundary}--\r\n".encode()
        req = urllib.request.Request(url.rstrip("/") + "/v1/transcribe", data=body, method="POST",
                                     headers={**headers, "Content-Type": f"multipart/form-data; boundary={boundary}"})
    else:
        q = {"model": model}
        if keywords is not None:
            q["keywords"] = json.dumps(keywords, ensure_ascii=False)
        if tau is not None:
            q["tau"] = str(tau)
        req = urllib.request.Request(url.rstrip("/") + "/v1/transcribe?" + urllib.parse.urlencode(q), data=wav, method="POST",
                                     headers={**headers, "Content-Type": "audio/wav"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as r:
        body = json.load(r)
    return body, (time.perf_counter() - t0) * 1000


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--lists", required=True)
    ap.add_argument("--conditions", default="none,bias@0,bias@10,bias@50,bias@500,dis@50")
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--key", default=None)
    ap.add_argument("--query", action="store_true", help="send the list as a query parameter instead of a form field")
    ap.add_argument("--out", required=True, help="hyps jsonl for the benchmark scorer")
    ap.add_argument("--ref", default=None, help="hyps jsonl written by `typhoon-asr-edge spot` to compare with, line by line")
    ap.add_argument("--stats", default=None, help="per-request timing / hit records (json)")
    ap.add_argument("--spoken-from", default=None, help="manifest whose entity annotations supply spoken forms for the entries (see above)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.manifest, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    lists = read_lists(args.lists)
    conds = [c.strip() for c in args.conditions.split(",") if c.strip()]
    spoken = {}
    if args.spoken_from:
        for l in open(args.spoken_from, encoding="utf-8"):
            if not l.strip():
                continue
            for e in json.loads(l).get("entities", []):
                forms = spoken.setdefault(e["span_text"], [])
                for f in [e.get("form_th")] + list(e.get("form_th_alt") or []):
                    if f and f != e["span_text"] and f not in forms:
                        forms.append(f)
        n_with = sum(1 for v in spoken.values() if v)
        print(f"spoken forms for {n_with} of {len(spoken)} entities", file=sys.stderr)
    ref = {}
    if args.ref:
        for l in open(args.ref, encoding="utf-8"):
            if l.strip():
                r = json.loads(l)
                ref[(r["utt_id"], r["condition"])] = r["text"]
    out = open(args.out, "w", encoding="utf-8")
    recs = []
    n_diff, n_cmp, n_skip, n_err = 0, 0, 0, 0
    t_start = time.perf_counter()
    for i, r in enumerate(rows):
        wav = open(r["audio_filepath"], "rb").read()
        uid = r["id"]
        for c in conds:
            kws = None
            if c != "none":
                kws = lists.get((uid, c))
                if kws is None:
                    n_skip += 1
                    continue
            sent = kws
            if kws is not None and spoken:
                sent = [{"text": k, "spoken": spoken[k]} if spoken.get(k) else k for k in kws]
            try:
                body, rt = post(args.url, wav, args.model, sent, args.tau, args.key, not args.query)
            except urllib.error.HTTPError as e:
                n_err += 1
                if n_err <= 5:
                    print(f"{uid} {c}: HTTP {e.code} {e.read().decode(errors='replace')[:200]}", file=sys.stderr)
                continue
            text = body.get("text", "")
            out.write(json.dumps({"utt_id": uid, "condition": c, "text": text}, ensure_ascii=False) + "\n")
            tm = body.get("timing_ms", {})
            recs.append({"utt_id": uid, "condition": c, "n_keywords": len(kws) if kws else 0, "n_hits": len(body.get("keywords") or []),
                         "duration": r.get("duration"), "kws_ms": tm.get("keywords", 0.0), "server_ms": tm.get("total"),
                         "encoder_ms": tm.get("encoder"), "decoder_ms": tm.get("decoder"), "rt_ms": rt})
            if ref:
                n_cmp += 1
                want = ref.get((uid, c))
                if want is None:
                    print(f"{uid} {c}: not in --ref", file=sys.stderr)
                elif want != text:
                    n_diff += 1
                    if n_diff <= 5:
                        print(f"DIFF {uid} {c}:\n  spot: {want}\n  api:  {text}", file=sys.stderr)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(rows)} utts, {len(recs)} requests, {time.perf_counter() - t_start:.0f} s", file=sys.stderr)
    out.close()
    # per-condition summary
    summary = {}
    for c in conds:
        rs = [x for x in recs if x["condition"] == c]
        if not rs:
            continue
        kw = [x["kws_ms"] for x in rs]
        tot = [x["server_ms"] for x in rs if x["server_ms"] is not None]
        summary[c] = {"requests": len(rs), "keywords_mean": statistics.mean(x["n_keywords"] for x in rs),
                      "hits_total": sum(x["n_hits"] for x in rs), "hits_per_request": statistics.mean(x["n_hits"] for x in rs),
                      "kws_ms_mean": statistics.mean(kw), "kws_ms_p50": pct(kw, 50), "kws_ms_p99": pct(kw, 99), "kws_ms_max": max(kw),
                      "server_ms_mean": statistics.mean(tot), "server_ms_p50": pct(tot, 50), "server_ms_p99": pct(tot, 99)}
    print(json.dumps({"conditions": summary, "compared": n_cmp, "different": n_diff, "skipped": n_skip, "http_errors": n_err,
                      "seconds": time.perf_counter() - t_start}, ensure_ascii=False, indent=1))
    if args.stats:
        Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
        json.dump({"summary": summary, "compared": n_cmp, "different": n_diff, "http_errors": n_err, "records": recs}, open(args.stats, "w", encoding="utf-8"), ensure_ascii=False)
    if (ref and n_diff) or n_err:
        sys.exit(1)


if __name__ == "__main__":
    main()
