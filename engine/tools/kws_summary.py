#!/usr/bin/env python3
"""Summarise the per-request records of kws_api_check.py (--stats) as a table, one row per
condition: requests, list size, hits per request, keyword time (mean / p50 / p99 / max, ms) and the
server's total time (mean / p99). Markdown with --md; several files side by side by giving each
a label: `kws_summary.py --md prune=api_stats.json noprune=api_stats_noprune.json`.
"""
import json
import statistics
import sys


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def rows(path):
    import gzip
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        d = json.load(f)
    recs = d["records"]
    out = {}
    def order(c):  # none first, then by family and list size (bias@0 < bias@10 < bias@500), named sizes after the numbers
        fam, _, size = c.partition("@")
        return (c != "none", fam, 0 if size.isdigit() else 1, int(size) if size.isdigit() else 0, size)

    for c in sorted({r["condition"] for r in recs}, key=order):
        rs = [r for r in recs if r["condition"] == c]
        kw = [r["kws_ms"] for r in rs]
        tot = [r["server_ms"] for r in rs if r["server_ms"] is not None]
        out[c] = {"n": len(rs), "list": statistics.mean(r["n_keywords"] for r in rs), "hits": statistics.mean(r["n_hits"] for r in rs),
                  "kws_mean": statistics.mean(kw), "kws_p50": pct(kw, 50), "kws_p99": pct(kw, 99), "kws_max": max(kw),
                  "tot_mean": statistics.mean(tot), "tot_p99": pct(tot, 99), "dur": statistics.mean(r["duration"] for r in rs)}
    return out, {k: d.get(k) for k in ("compared", "different", "http_errors")}


def main():
    md = "--md" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--md"]
    files = [(a.split("=", 1) if "=" in a else (a, a)) for a in args]
    data = [(label, *rows(path)) for label, path in files]
    conds = list(data[0][1].keys())
    if md:
        hdr = "| condition | requests | list | hits/req |" + "".join(f" {l}: keywords ms mean / p50 / p99 / max | {l}: server ms mean / p99 |" for l, _, _ in data)
        print(hdr)
        print("|" + "---|" * (hdr.count("|") - 1))
        for c in conds:
            r0 = data[0][1][c]
            line = f"| {c} | {r0['n']} | {r0['list']:.0f} | {r0['hits']:.2f} |"
            for _, rs, _ in data:
                r = rs.get(c)
                line += (f" {r['kws_mean']:.2f} / {r['kws_p50']:.2f} / {r['kws_p99']:.1f} / {r['kws_max']:.0f} | {r['tot_mean']:.1f} / {r['tot_p99']:.0f} |" if r else " – | – |")
            print(line)
        for l, _, meta in data:
            print(f"\n{l}: compared {meta['compared']}, different {meta['different']}, http errors {meta['http_errors']}")
    else:
        for l, rs, meta in data:
            print(f"== {l}: compared {meta['compared']} different {meta['different']} http_errors {meta['http_errors']}")
            for c, r in rs.items():
                print(f"  {c:9s} n={r['n']:4d} list {r['list']:5.1f} hits/req {r['hits']:.2f} | kws ms {r['kws_mean']:6.2f} / {r['kws_p50']:6.2f} / {r['kws_p99']:6.1f} / {r['kws_max']:6.1f} | server ms {r['tot_mean']:6.1f} / {r['tot_p99']:6.1f} | audio {r['dur']:.1f} s")


if __name__ == "__main__":
    main()
