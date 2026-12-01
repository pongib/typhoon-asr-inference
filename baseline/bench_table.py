#!/usr/bin/env python3
"""The benchmark tables from what bench_table.sh and bench_table_server.sh wrote.

  python baseline/bench_table.py LABEL=DIR [LABEL=DIR ...] [--json summary.json]

One DIR per machine (the <out dir> of the two scripts). Prints markdown - time per utterance by
thread count, long form, CER, real-time streams, the server - and with --json keeps every number
(what the charts and the documents are written from). CER is `cer_norm` of asr_metrics.py, in
percent, the same code that scores the NeMo baseline.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_metrics import both_cers  # noqa: E402

ORDER = ["typhoon-asr-realtime", "typhoon-isan-asr-realtime", "typhoon-asr-edge", "typhoon-asr-edge-streaming"]


def load(p):
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def bench(p):
    """One `bench` result: milliseconds, RTFx, CER, backend."""
    d = load(p)
    if not d or not d.get("utts"):
        return None
    lat = d["latency_s"]
    c = both_cers([u["ref"] for u in d["utts"]], [u["hyp"] for u in d["utts"]])
    first = [u["total_s"] for u in d["utts"][:300]]  # the utterances NeMo's latency runs take (--limit 300)
    return {"n": d["n_utts"], "threads": d["threads"], "backend": d["backend"], "mean_ms": lat["mean"] * 1e3, "p50_ms": lat["p50"] * 1e3,
            "p99_ms": lat["p99"] * 1e3, "mean300_ms": sum(first) / len(first) * 1e3, "rtfx": d["rtfx"], "cer": c["cer_norm"] * 100,
            "audio_mean_s": d["audio_seconds"] / d["n_utts"]}


def machine(root):
    root = Path(root)
    out = {"info": {}, "models": {}}
    if (root / "machine.txt").exists():
        for line in (root / "machine.txt").read_text(encoding="utf-8").splitlines():
            k, _, v = line.partition(": ")
            out["info"][k] = v
    for mdir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: (ORDER.index(p.name) if p.name in ORDER else len(ORDER), p.name)):
        m = {"latency": {}, "long": {}, "greedy": None, "streams": {}, "server": [], "rss_mb": {}, "nemo": {}}
        for f in sorted(mdir.glob("*.json")):
            name = f.stem
            if (t := re.fullmatch(r"gs2_bench_t(\d+)", name)):
                m["latency"][int(t[1])] = bench(f)
            elif re.fullmatch(r"gs2_bench_greedy_t\d+", name):
                m["greedy"] = bench(f)
            elif (t := re.fullmatch(r"(tvspeech|contextasr)_t\d+", name)):
                m["long"][t[1]] = bench(f)
            elif (t := re.fullmatch(r"streams_(\d+)_(\d+)(_tvspeech)?_x(\d+)", name)):
                d = load(f)
                if d:
                    m["streams"][f"{t[1]},{t[2]}" + (" tvspeech" if t[3] else "")] = {
                        "at_once": d["concurrency"], "streams": d["audio_per_wall"], "step_ms": d["step_ms"]["mean"], "step_p99_ms": d["step_ms"]["p99"]}
            elif (t := re.fullmatch(r"nemo_latency_t(\d+)", name)):
                d = load(f)
                xs = sorted(u["total_s"] for u in (d or {}).get("utts", []))
                if xs:
                    m["nemo"][int(t[1])] = {"n": len(xs), "mean_ms": sum(xs) / len(xs) * 1e3, "p99_ms": xs[min(len(xs) - 1, int(0.99 * len(xs)))] * 1e3}
            elif (t := re.fullmatch(r"server_w(\d+)_b(\d+)_c(\d+)", name)):
                d = load(f)
                if d:
                    m["server"].append({"workers": int(t[1]), "batch": int(t[2]), "clients": int(t[3]), "ok": d["ok"], "requests": d["requests"],
                                        "req_per_min": d["req_per_min"], "mean_ms": d["latency_s"]["mean"] * 1e3, "p99_ms": d["latency_s"]["p99"] * 1e3})
        for f in mdir.glob("server_w*_b*.rss_kb"):
            try:
                m["rss_mb"][f.stem] = int(f.read_text().strip()) / 1024
            except ValueError:
                pass
        m["server"].sort(key=lambda r: (r["workers"], r["batch"], r["clients"]))
        m["latency"] = {t: v for t, v in sorted(m["latency"].items()) if v}
        if m["latency"] or m["server"]:
            out["models"][mdir.name] = m
    return out


def f1(x):
    return "–" if x is None else f"{x:.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("machines", nargs="+", metavar="LABEL=DIR")
    ap.add_argument("--json")
    args = ap.parse_args()
    data = {}
    for spec in args.machines:
        label, _, root = spec.partition("=")
        data[label] = machine(root)
    if args.json:
        json.dump(data, open(args.json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    for label, mc in data.items():
        print(f"\n## {label}\n")
        for k, v in mc["info"].items():
            print(f"- {k}: {v}")
        threads = sorted({t for m in mc["models"].values() for t in m["latency"]})
        if threads:
            print("\ngs2_bench, one request at a time: mean ms per utterance (p99)\n")
            print("| model | backend | " + " | ".join(f"{t} thread{'s' if t > 1 else ''}" for t in threads) + " | fastest, × real time |")
            print("|---|---|" + "---:|" * (len(threads) + 1))
            for name, m in mc["models"].items():
                if not m["latency"]:
                    continue
                best = min(m["latency"].values(), key=lambda r: r["mean_ms"])
                cells = [f"{m['latency'][t]['mean_ms']:.1f} ({m['latency'][t]['p99_ms']:.0f})" if t in m["latency"] else "–" for t in threads]
                print(f"| {name} | {best['backend']} | " + " | ".join(cells) + f" | {best['rtfx']:.0f} |")
        if any(m["nemo"] for m in mc["models"].values()):
            print("\nNeMo on the same machine, one request at a time, over the same first utterances: mean ms per utterance\n")
            print("| model | threads | utterances | NeMo (p99) | this engine | × |")
            print("|---|---:|---:|---:|---:|---:|")
            for name, m in mc["models"].items():
                for t, n in sorted(m["nemo"].items()):
                    e = m["latency"].get(t)
                    print(f"| {name} | {t} | {n['n']} | {n['mean_ms']:.1f} ({n['p99_ms']:.0f}) | {f1(e and e['mean300_ms'])} | {(n['mean_ms'] / e['mean300_ms']) if e else 0:.1f} |")
        print("\nCER (%) and the long sets\n")
        print("| model | gs2_bench | gs2_bench, greedy | TVSpeech | thai-contextasr-bench | TVSpeech ms | contextasr ms |")
        print("|---|---:|---:|---:|---:|---:|---:|")
        for name, m in mc["models"].items():
            if not m["latency"]:
                continue
            g = m["latency"][max(m["latency"])]
            tv, cx = m["long"].get("tvspeech"), m["long"].get("contextasr")
            print(f"| {name} | {g['cer']:.2f} | {('%.2f' % m['greedy']['cer']) if m['greedy'] else '–'} | {('%.2f' % tv['cer']) if tv else '–'} | "
                  f"{('%.2f' % cx['cer']) if cx else '–'} | {f1(tv and tv['mean_ms'])} | {f1(cx and cx['mean_ms'])} |")
        for name, m in mc["models"].items():
            if m["streams"]:
                print(f"\nreal-time streams, {name}\n")
                print("| context (frames left, right) | streams at once | audio seconds per wall second | compute per chunk, mean (p99) ms |")
                print("|---|---:|---:|---:|")
                for ctx, s in m["streams"].items():
                    print(f"| {ctx} | {s['at_once']} | {s['streams']:.0f} | {s['step_ms']:.1f} ({s['step_p99_ms']:.1f}) |")
        if any(m["server"] for m in mc["models"].values()):
            print("\nserver, closed loop over gs2_bench\n")
            print("| model | workers | batch | clients | requests per minute | mean ms (p99) | answered |")
            print("|---|---:|---:|---:|---:|---:|---:|")
            for name, m in mc["models"].items():
                for r in m["server"]:
                    print(f"| {name} | {r['workers']} | {r['batch']} | {r['clients']} | {r['req_per_min']:,.0f} | {r['mean_ms']:.0f} ({r['p99_ms']:.0f}) | {r['ok']} / {r['requests']} |")
                for k, v in m["rss_mb"].items():
                    print(f"\n{name} {k}: peak resident memory {v:,.0f} MB")


if __name__ == "__main__":
    main()
