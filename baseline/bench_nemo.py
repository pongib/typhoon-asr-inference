#!/usr/bin/env python3
"""Reference baseline (NVIDIA NeMo) for the models this repo serves, e.g.
  --nemo models/typhoon-asr-realtime.nemo     (115M, RNN-T; the default)
  --nemo models/<hybrid-model>.nemo           (a TDT + CTC hybrid)
The checkpoints load unchanged in NeMo 2.4.0 with torch 2.8.0 and in NeMo 3.0.0 with torch 2.15.0
(CPU builds), and this script runs as it is under both. `--head tdt`
(default) decodes with the model's transducer head (greedy_batch, the model cards' numbers; RNN-T
or TDT, whichever the checkpoint has), `--head ctc` switches a hybrid model to its auxiliary CTC head.

Modes
  cer      batched model.transcribe() over a manifest -> CER (raw + normalized) and RTFx
  latency  sequential batch=1 -> per-utterance latency for (a) the public transcribe() API
           and (b) the direct in-memory path preprocessor->encoder->greedy RNNT decode,
           with per-stage timing. This is the number a serving stack (Triton, the Rust
           engine) has to beat.
  mp       W worker processes x T threads each, direct path, real concurrent load ->
           aggregate req/min and per-request latency percentiles.

Every run writes one JSON file with host/env info, aggregates and per-utterance rows.

Examples
  python bench_nemo.py --mode cer --manifest data/gs2_bench/manifest.jsonl --batch-size 16 --threads 8
  python bench_nemo.py --mode latency --manifest data/gs2_bench/manifest.jsonl --threads 8 --limit 300
  python bench_nemo.py --mode mp --manifest data/gs2_bench/manifest.jsonl --workers 8 --threads 1 --limit 400
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


# --------------------------------------------------------------------------------------
# helpers that do not need torch (so the mp parent stays light)
# --------------------------------------------------------------------------------------
def read_manifest(path, limit=None, min_dur=None, max_dur=None):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            d = float(r.get("duration", 0.0))
            if min_dur is not None and d < min_dur:
                continue
            if max_dur is not None and d > max_dur:
                continue
            rows.append(r)
    if limit:
        rows = rows[:limit]
    return rows


def pct(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def stats(xs):
    if not xs:
        return {}
    return {
        "n": len(xs),
        "mean": statistics.fmean(xs),
        "p50": pct(xs, 50),
        "p90": pct(xs, 90),
        "p95": pct(xs, 95),
        "p99": pct(xs, 99),
        "min": min(xs),
        "max": max(xs),
    }


def cpu_info():
    info = {"platform": platform.platform(), "machine": platform.machine(), "nproc": os.cpu_count()}
    try:
        txt = open("/proc/cpuinfo").read()
        for line in txt.splitlines():
            if line.startswith("model name"):
                info["model_name"] = line.split(":", 1)[1].strip()
                break
        flags = ""
        for line in txt.splitlines():
            if line.startswith("flags"):
                flags = line.split(":", 1)[1]
                break
        info["isa"] = sorted({f for f in flags.split() if f.startswith(("avx512", "amx", "avx_vnni"))})
    except Exception:
        pass
    try:
        import subprocess
        info["gce_machine_type"] = subprocess.run(
            ["curl", "-s", "-H", "Metadata-Flavor: Google",
             "http://metadata.google.internal/computeMetadata/v1/instance/machine-type"],
            capture_output=True, text=True, timeout=2).stdout.strip().split("/")[-1]
    except Exception:
        pass
    return info


def hyp_text(h):
    if h is None:
        return ""
    if isinstance(h, str):
        return h
    if isinstance(h, (list, tuple)):
        return hyp_text(h[0]) if h else ""
    return getattr(h, "text", str(h))


def duration_bucket(d):
    if d < 3:
        return "<3s"
    if d < 6:
        return "3-6s"
    if d < 10:
        return "6-10s"
    if d < 20:
        return "10-20s"
    return ">=20s"


# --------------------------------------------------------------------------------------
# torch/NeMo side
# --------------------------------------------------------------------------------------
def setup_threads(threads):
    os.environ.setdefault("OMP_NUM_THREADS", str(threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(threads))
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return torch


HEAD = os.environ.get("ASR_HEAD", "tdt")
ATT_CONTEXT = [int(v) for v in os.environ["ASR_ATT_CONTEXT"].split(",")] if os.environ.get("ASR_ATT_CONTEXT") else None


def load_model(nemo_path, device="cpu"):
    import logging
    import torch
    logging.getLogger("nemo_logger").setLevel(logging.ERROR)
    import nemo.collections.asr as nemo_asr
    from nemo.utils import logging as nemo_logging
    nemo_logging.setLevel(logging.ERROR)
    t0 = time.perf_counter()
    model = nemo_asr.models.ASRModel.restore_from(nemo_path, map_location=torch.device(device))
    if HEAD == "ctc":
        model.change_decoding_strategy(decoder_type="ctc", verbose=False)
    if ATT_CONTEXT:  # a streaming checkpoint trained with several attention contexts: use this one
        model.encoder.set_default_att_context_size(ATT_CONTEXT)
    model.eval()
    return model, time.perf_counter() - t0


def env_info(model=None):
    import torch
    out = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "torch_config": torch.__config__.parallel_info().splitlines()[:6],
        "mkldnn": bool(torch.backends.mkldnn.is_available()),
    }
    try:
        import nemo
        out["nemo"] = nemo.__version__
    except Exception:
        pass
    if model is not None:
        out["params"] = sum(p.numel() for p in model.parameters())
        out["decoding_strategy"] = str(model.cfg.decoding.get("strategy"))
        out["head"] = HEAD
        out["durations"] = list(model.cfg.decoding.get("durations") or [])
    return out


def load_wav(path):
    import numpy as np
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    assert sr == 16000, f"{path}: expected 16 kHz, got {sr}"
    return np.ascontiguousarray(audio)


class DirectPath:
    """preprocessor -> encoder -> greedy RNNT decode on an in-memory waveform."""

    def __init__(self, model):
        import torch
        self.torch = torch
        self.model = model

    def run(self, audio):
        torch = self.torch
        t = {}
        # NeMo's transcribe() leaves encoder/decoder submodules in training mode afterwards
        # (freeze/unfreeze round-trip), which turns dropout back on. Force eval every call.
        self.model.eval()
        with torch.inference_mode():
            t0 = time.perf_counter()
            dev = next(self.model.parameters()).device
            sig = torch.from_numpy(audio).unsqueeze(0).to(dev)
            length = torch.tensor([audio.shape[0]], dtype=torch.long, device=dev)
            feats, flen = self.model.preprocessor(input_signal=sig, length=length)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            enc, elen = self.model.encoder(audio_signal=feats, length=flen)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t2 = time.perf_counter()
            if HEAD == "ctc":
                logp = self.model.ctc_decoder(encoder_output=enc)
                hyps = self.model.ctc_decoding.ctc_decoder_predictions_tensor(
                    logp, decoder_lengths=elen, return_hypotheses=False)
            else:
                hyps = self.model.decoding.rnnt_decoder_predictions_tensor(
                    encoder_output=enc, encoded_lengths=elen, return_hypotheses=False)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t3 = time.perf_counter()
        if isinstance(hyps, tuple):
            hyps = hyps[0]
        t["feat_s"] = t1 - t0
        t["enc_s"] = t2 - t1
        t["dec_s"] = t3 - t2
        t["total_s"] = t3 - t0
        t["enc_frames"] = int(elen[0])
        return hyp_text(hyps), t


# --------------------------------------------------------------------------------------
# modes
# --------------------------------------------------------------------------------------
def mode_cer(args, rows):
    torch = setup_threads(args.threads)
    from asr_metrics import both_cers
    model, load_s = load_model(args.nemo, args.device)
    paths = [r["audio_filepath"] for r in rows]
    refs = [r["text"] for r in rows]
    total_audio = sum(float(r["duration"]) for r in rows)
    # warmup
    with torch.inference_mode():
        model.transcribe(audio=paths[: min(args.warmup, len(paths))], batch_size=args.batch_size,
                         num_workers=0, verbose=False)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.transcribe(audio=paths, batch_size=args.batch_size, num_workers=0, verbose=False)
    wall = time.perf_counter() - t0
    hyps = [hyp_text(h) for h in out]
    cers = both_cers(refs, hyps)
    result = {
        "mode": "cer", "manifest": args.manifest, "dataset": args.dataset,
        "batch_size": args.batch_size, "threads": args.threads, "n_utts": len(rows),
        "audio_seconds": total_audio, "wall_seconds": wall, "rtfx": total_audio / wall,
        "model_load_s": load_s, **cers,
        "utts": [{"id": r.get("id"), "duration": r["duration"], "ref": ref, "hyp": hyp}
                 for r, ref, hyp in zip(rows, refs, hyps)],
    }
    return result, model


def mode_latency(args, rows):
    torch = setup_threads(args.threads)
    from asr_metrics import both_cers
    model, load_s = load_model(args.nemo, args.device)
    direct = DirectPath(model)
    # warmup both paths
    for r in rows[: args.warmup]:
        with torch.inference_mode():
            model.transcribe(audio=[r["audio_filepath"]], batch_size=1, num_workers=0, verbose=False)
        direct.run(load_wav(r["audio_filepath"]))
    utts = []
    for r in rows:
        audio = load_wav(r["audio_filepath"])
        # (b) direct path first (what a server would do)
        hyp_d, t = direct.run(audio)
        # (a) public API incl. its temp-manifest/dataloader overhead
        if not args.skip_api:
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = model.transcribe(audio=[r["audio_filepath"]], batch_size=1, num_workers=0, verbose=False)
            api_s = time.perf_counter() - t0
            hyp_a = hyp_text(out)
        else:
            api_s, hyp_a = None, None
        utts.append({"id": r.get("id"), "duration": r["duration"], "ref": r["text"],
                     "hyp": hyp_d, "hyp_api": hyp_a, "api_s": api_s, **t})
    durs = [u["duration"] for u in utts]
    direct_lat = [u["total_s"] for u in utts]
    result = {
        "mode": "latency", "manifest": args.manifest, "dataset": args.dataset, "threads": args.threads,
        "n_utts": len(utts), "model_load_s": load_s,
        "audio_duration": stats(durs),
        "direct": {
            "latency_s": stats(direct_lat),
            "rtf": stats([u["total_s"] / u["duration"] for u in utts]),
            "feat_s": stats([u["feat_s"] for u in utts]),
            "enc_s": stats([u["enc_s"] for u in utts]),
            "dec_s": stats([u["dec_s"] for u in utts]),
            "req_per_min_sequential": 60.0 / statistics.fmean(direct_lat),
        },
        "by_duration_bucket": {},
        "utts": utts,
    }
    if not args.skip_api:
        api_lat = [u["api_s"] for u in utts]
        result["api"] = {"latency_s": stats(api_lat),
                         "rtf": stats([u["api_s"] / u["duration"] for u in utts]),
                         "req_per_min_sequential": 60.0 / statistics.fmean(api_lat)}
        result["api_vs_direct_agree"] = sum(u["hyp"] == u["hyp_api"] for u in utts) / len(utts)
    buckets = {}
    for u in utts:
        buckets.setdefault(duration_bucket(u["duration"]), []).append(u)
    for b, us in buckets.items():
        result["by_duration_bucket"][b] = {
            "n": len(us), "audio_mean": statistics.fmean(x["duration"] for x in us),
            "direct_latency": stats([x["total_s"] for x in us]),
            "direct_rtf_mean": statistics.fmean(x["total_s"] / x["duration"] for x in us),
        }
    result.update({f"direct_{k}": v for k, v in both_cers([u["ref"] for u in utts], [u["hyp"] for u in utts]).items()})
    return result, model


def _mp_worker(wid, nworkers, nemo_path, items, threads, warmup, barrier, q, device="cpu"):
    torch = setup_threads(threads)
    model, load_s = load_model(nemo_path, device)
    direct = DirectPath(model)
    mine = items[wid::nworkers]
    audios = [(r, load_wav(r["audio_filepath"])) for r in mine]
    for _, a in audios[:warmup]:
        direct.run(a)
    barrier.wait()
    recs = []
    for r, a in audios:
        s = time.perf_counter()
        hyp, t = direct.run(a)
        e = time.perf_counter()
        recs.append({"id": r.get("id"), "duration": r["duration"], "start": s, "end": e,
                     "latency_s": e - s, "hyp": hyp, "ref": r["text"], "worker": wid})
    q.put((wid, load_s, recs))


def mode_mp(args, rows):
    import multiprocessing as mp
    from asr_metrics import both_cers
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(args.workers)
    q = ctx.Queue()
    procs = [ctx.Process(target=_mp_worker,
                         args=(w, args.workers, args.nemo, rows, args.threads, args.warmup, barrier, q, args.device))
             for w in range(args.workers)]
    for p in procs:
        p.start()
    recs, loads = [], []
    for _ in procs:
        wid, load_s, r = q.get()
        loads.append(load_s)
        recs.extend(r)
    for p in procs:
        p.join()
    t_start = min(r["start"] for r in recs)
    t_end = max(r["end"] for r in recs)
    wall = t_end - t_start
    lat = [r["latency_s"] for r in recs]
    audio = sum(r["duration"] for r in recs)
    result = {
        "mode": "mp", "manifest": args.manifest, "dataset": args.dataset,
        "workers": args.workers, "threads_per_worker": args.threads, "n_utts": len(recs),
        "wall_seconds": wall, "audio_seconds": audio, "rtfx": audio / wall,
        "req_per_min": len(recs) / wall * 60.0,
        "latency_s": stats(lat),
        "rtf": stats([r["latency_s"] / r["duration"] for r in recs]),
        "model_load_s": stats(loads),
        "utts": recs,
    }
    result.update({f"direct_{k}": v for k, v in both_cers([r["ref"] for r in recs], [r["hyp"] for r in recs]).items()})
    return result, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cer", "latency", "mp"], required=True)
    ap.add_argument("--nemo", default=str(HERE.parent / "models" / "typhoon-asr-realtime.nemo"))
    ap.add_argument("--head", choices=["tdt", "ctc"], default="tdt", help="which head of the hybrid model decodes")
    ap.add_argument("--att-context", default=None, help="L,R: one of a multi-context streaming checkpoint's attention contexts instead of its default")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dataset", default=None, help="label; defaults to manifest parent dir name")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cpu", help="cpu or cuda")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-dur", type=float, default=None)
    ap.add_argument("--max-dur", type=float, default=None)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--skip-api", action="store_true", help="latency mode: skip the transcribe() API timing")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    global HEAD, ATT_CONTEXT
    HEAD = args.head
    os.environ["ASR_HEAD"] = args.head  # mp workers (spawned) read it back
    if args.att_context:
        ATT_CONTEXT = [int(v) for v in args.att_context.split(",")]
        os.environ["ASR_ATT_CONTEXT"] = args.att_context
    args.dataset = args.dataset or Path(args.manifest).resolve().parent.name
    rows = read_manifest(args.manifest, args.limit, args.min_dur, args.max_dur)
    if not rows:
        sys.exit("empty manifest selection")
    t0 = time.time()
    fn = {"cer": mode_cer, "latency": mode_latency, "mp": mode_mp}[args.mode]
    result, model = fn(args, rows)
    if args.mode != "mp":
        result["env"] = env_info(model)
    else:
        setup_threads(args.threads)
        result["env"] = env_info(None)
    result["host"] = cpu_info()
    result["args"] = vars(args)
    # Thai time (ICT = UTC+7), the convention of this project's result files
    result["started_ict"] = time.strftime("%Y-%m-%d %H:%M:%S ICT", time.gmtime(t0 + 7 * 3600))
    result["elapsed_s"] = time.time() - t0
    out = args.out
    if not out:
        stem = f"{args.mode}_{args.dataset}_{args.head}_t{args.threads}"
        if args.mode == "cer":
            stem += f"_b{args.batch_size}"
        if args.mode == "mp":
            stem += f"_w{args.workers}"
        if args.tag:
            stem += f"_{args.tag}"
        out = str(HERE / "results" / (result["host"].get("gce_machine_type") or platform.node()) / f"{stem}.json")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    # console summary
    summary = {k: v for k, v in result.items() if k not in ("utts", "host", "env", "args", "by_duration_bucket")}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
