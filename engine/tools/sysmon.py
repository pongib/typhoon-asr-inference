#!/usr/bin/env python3
"""Sample CPU utilisation (from /proc/stat) and a process's RSS every second for --seconds,
then print a JSON summary. stdlib only.

  python sysmon.py --pid $(pgrep -f typhoon-asr-edge-server) --seconds 60 --out mon.json
"""
import argparse
import json
import os
import time


def cpu_times():
    out = {}
    with open("/proc/stat") as f:
        for line in f:
            if line.startswith("cpu"):
                parts = line.split()
                vals = list(map(int, parts[1:]))
                idle = vals[3] + vals[4]  # idle + iowait
                out[parts[0]] = (sum(vals), idle)
    return out


def rss_mb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except FileNotFoundError:
        return None
    return None


def mem_used_mb():
    info = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":")
            info[k] = int(v.split()[0])
    return (info["MemTotal"] - info["MemAvailable"]) / 1024.0, info["MemTotal"] / 1024.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, default=None)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    import signal
    stop = {"flag": False}

    def _stop(_sig, _frm):
        stop["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    samples = []
    prev = cpu_times()
    t_end = time.time() + args.seconds
    while time.time() < t_end and not stop["flag"]:
        time.sleep(args.interval)
        cur = cpu_times()
        util = {}
        for k in cur:
            dt = cur[k][0] - prev[k][0]
            di = cur[k][1] - prev[k][1]
            util[k] = 100.0 * (dt - di) / dt if dt > 0 else 0.0
        prev = cur
        used, total = mem_used_mb()
        samples.append({"t": time.time(), "cpu": util, "rss_mb": rss_mb(args.pid) if args.pid else None,
                        "mem_used_mb": used, "mem_total_mb": total})
    if not samples:
        return
    per_core = sorted(k for k in samples[0]["cpu"] if k != "cpu")
    agg = [s["cpu"]["cpu"] for s in samples]
    summary = {
        "seconds": args.seconds, "n_samples": len(samples), "n_cores": len(per_core),
        "cpu_total_pct": {"mean": sum(agg) / len(agg), "max": max(agg)},
        "cpu_per_core_mean_pct": {k: sum(s["cpu"][k] for s in samples) / len(samples) for k in per_core},
        "rss_mb": {"max": max((s["rss_mb"] or 0) for s in samples), "last": samples[-1]["rss_mb"]},
        "mem_used_mb": {"max": max(s["mem_used_mb"] for s in samples), "total": samples[-1]["mem_total_mb"]},
        "load1": os.getloadavg()[0],
    }
    print(json.dumps(summary))
    if args.out:
        json.dump({**summary, "samples": samples}, open(args.out, "w"))


if __name__ == "__main__":
    main()
