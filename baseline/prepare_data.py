#!/usr/bin/env python3
"""Download the public evaluation sets and lay them out the way the engine's tools read them:
data/<set>/wav/*.wav (16 kHz mono PCM16) and data/<set>/manifest.jsonl with one
{"id", "audio_filepath", "duration", "text"} object per line.

Sets
  tvspeech     typhoon-ai/TVSpeech: 570 utterances, 3.75 h, long-form video speech (mean 23.7 s)
  gs2_bench    the 1,000 utterances of typhoon-ai/gigaspeech2-typhoon with their audio (short clips,
               mean 3.7 s) - the accuracy set of the Typhoon ASR report. That repository holds the
               transcripts only; the audio is a dataset of its own on the Hub, called gs2_bench:
               give its repository id with --gs2-audio (or GS2_BENCH_AUDIO)
  contextasr   wayu-ai/thai-contextasr-bench: 2,062 utterances with bias lists; the benchmark's
               scorer, scripts and lists are kept next to the manifest (keyword boosting)

Usage
  pip install huggingface_hub pyarrow soundfile numpy        (librosa too if a set is not 16 kHz)
  python baseline/prepare_data.py --sets tvspeech contextasr
  python baseline/prepare_data.py --sets gs2_bench --gs2-audio OWNER/gs2_bench

The sets are public; HF_TOKEN is passed on when it is set (a dataset whose terms you accepted on
the Hub needs it). ASR_DATA overrides the output directory (default: data/ in the repository).
Each dataset keeps its own licence - read its card before using it for anything but evaluation.
"""
import argparse
import gzip
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("ASR_DATA", HERE.parent / "data"))
TOKEN = os.environ.get("HF_TOKEN") or None

PARQUET_SETS = {
    # name: (dataset repository, split); the repository of gs2_bench's audio comes from --gs2-audio
    "gs2_bench": (os.environ.get("GS2_BENCH_AUDIO") or None, "test"),
    "tvspeech": ("typhoon-ai/TVSpeech", "test"),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def write_wav16k(dst: Path, audio: np.ndarray, sr: int) -> float:
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio.astype(np.float32), orig_sr=sr, target_sr=16000)
        sr = 16000
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), audio, sr, subtype="PCM_16")
    return len(audio) / sr


def write_manifest(set_dir: Path, rows):
    rows = [r for r in rows if r]
    with open(set_dir / "manifest.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tot = sum(r["duration"] for r in rows)
    log(f"{set_dir.name}: {len(rows)} utts, {tot / 3600:.2f} h, mean {tot / max(len(rows), 1):.2f} s")


def prep_parquet(set_name, repo, split):
    """Datasets stored as parquet shards with the columns audio_id, audio{bytes}, sentence."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi, hf_hub_download
    set_dir = DATA / set_name
    wav_dir = set_dir / "wav"
    shards = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset", token=TOKEN)
                    if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
    if not shards:
        sys.exit(f"{repo}: no data/{split}-*.parquet file")
    rows = []
    for shard in shards:
        table = pq.read_table(hf_hub_download(repo, shard, repo_type="dataset", token=TOKEN))
        for r in table.to_pylist():
            aid = r["audio_id"]
            audio, sr = sf.read(io.BytesIO(r["audio"]["bytes"]), dtype="float32")
            dst = wav_dir / f"{aid}.wav"
            dur = write_wav16k(dst, audio, sr)
            rows.append({"id": aid, "audio_filepath": str(dst), "duration": dur, "text": r["sentence"]})
    write_manifest(set_dir, rows)


def prep_contextasr():
    from huggingface_hub import snapshot_download
    set_dir = DATA / "contextasr"
    wav_dir = set_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    repo = "wayu-ai/thai-contextasr-bench"
    local = snapshot_download(repo, repo_type="dataset", token=TOKEN,
                              allow_patterns=["audio/*", "data/utterances.jsonl", "data/bias_lists.jsonl.gz",
                                              "scorer/*", "scripts/*", "docs/*", "README.md"])
    local = Path(local)
    # keep the benchmark kit (scorer, lists) next to the manifest. The hub cache's files are
    # read-only and so are their copies, so a re-run must make the destination writable first.
    def copy_rw(src, dst):
        if os.path.exists(dst):
            os.chmod(dst, 0o644)
        shutil.copy(src, dst)

    for sub in ("scorer", "scripts", "docs"):
        if (local / sub).exists():
            shutil.copytree(local / sub, set_dir / sub, dirs_exist_ok=True, copy_function=copy_rw)
    for f in ("data/utterances.jsonl", "data/bias_lists.jsonl.gz", "README.md"):
        (set_dir / f).parent.mkdir(parents=True, exist_ok=True)
        copy_rw(local / f, set_dir / f)
    rows = []
    n_missing = 0
    for line in open(local / "data/utterances.jsonl", encoding="utf-8"):
        u = json.loads(line)
        src = local / u["wav"]
        if not src.exists():
            n_missing += 1
            continue
        audio, sr = sf.read(str(src), dtype="float32")
        dst = wav_dir / f"{u['utt_id']}.wav"
        dur = write_wav16k(dst, audio, sr)
        rows.append({"id": u["utt_id"], "audio_filepath": str(dst), "duration": dur, "text": u["text"],
                     "split": u.get("split"), "entity_free": u.get("entity_free"),
                     "entities": u.get("entities", [])})
    if n_missing:
        log(f"contextasr: {n_missing} utterances without audio in the repo (skipped)")
    write_manifest(set_dir, rows)
    n_lists = sum(1 for _ in gzip.open(set_dir / "data/bias_lists.jsonl.gz", "rt", encoding="utf-8"))
    log(f"contextasr: {n_lists} bias-list rows kept at {set_dir / 'data/bias_lists.jsonl.gz'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", nargs="+", default=["tvspeech"], choices=[*PARQUET_SETS, "contextasr"])
    ap.add_argument("--gs2-audio", metavar="OWNER/NAME", default=PARQUET_SETS["gs2_bench"][0],
                    help="the dataset repository that holds the audio of gs2_bench (default: $GS2_BENCH_AUDIO)")
    args = ap.parse_args()
    if "gs2_bench" in args.sets and not args.gs2_audio:
        ap.error("gs2_bench: give the dataset repository of its audio with --gs2-audio OWNER/NAME (or GS2_BENCH_AUDIO)")
    DATA.mkdir(parents=True, exist_ok=True)
    for s in args.sets:
        log("=== preparing", s)
        if s == "gs2_bench":
            prep_parquet(s, args.gs2_audio, "test")
        elif s in PARQUET_SETS:
            prep_parquet(s, *PARQUET_SETS[s])
        else:
            prep_contextasr()


if __name__ == "__main__":
    main()
