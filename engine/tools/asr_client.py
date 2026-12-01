#!/usr/bin/env python3
"""Minimal client for typhoon-asr-edge-server.

  python asr_client.py --url https://<host> [--key KEY] clip1.wav clip2.mp3 ...
  python asr_client.py --url http://127.0.0.1:8080 --mic 5      # record 5 s from the default mic

Any input format is converted to 16 kHz mono PCM16 WAV locally (ffmpeg if available, else
librosa/soundfile). Prints the transcript and the server's timing breakdown per file.
"""
import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import wave


def to_wav16k(path: str) -> bytes:
    if path.lower().endswith(".wav"):
        try:
            with wave.open(path, "rb") as w:
                if w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2:
                    return open(path, "rb").read()
        except wave.Error:
            pass
    if shutil.which("ffmpeg"):
        out = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "16000", "-f", "wav", "-"],
                             capture_output=True, check=True).stdout
        return out
    import numpy as np
    import soundfile as sf
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:
        import librosa
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def record_mic(seconds: float) -> bytes:
    if not shutil.which("ffmpeg"):
        sys.exit("--mic needs ffmpeg")
    dev = ["-f", "avfoundation", "-i", ":0"] if sys.platform == "darwin" else ["-f", "pulse", "-i", "default"]
    print(f"recording {seconds:.0f} s …", file=sys.stderr)
    return subprocess.run(["ffmpeg", "-v", "error", *dev, "-t", str(seconds), "-ac", "1", "-ar", "16000", "-f", "wav", "-"],
                          capture_output=True, check=True).stdout


MODEL = None  # --model: which of the server's loaded models to use (default: the server's first one)
KEYWORDS = None  # --keywords: comma-separated list for keyword boosting (models with a CTC head)
TAU = None  # --tau: threshold for the keywords


def query() -> str:
    """the query string shared by /v1/transcribe and /v1/stream"""
    ps = []
    if MODEL:
        ps.append("model=" + urllib.parse.quote(MODEL))
    if KEYWORDS:
        ps.append("keywords=" + urllib.parse.quote(KEYWORDS))
    if TAU is not None:
        ps.append(f"tau={TAU}")
    return ("?" + "&".join(ps)) if ps else ""


def send(url: str, key: str | None, wav: bytes):
    req = urllib.request.Request(url.rstrip("/") + "/v1/transcribe" + query(), data=wav, method="POST",
                                 headers={"Content-Type": "audio/wav", **({"Authorization": f"Bearer {key}"} if key else {})})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=120) as r:
        body = json.load(r)
    return body, (time.perf_counter() - t0) * 1000


async def stream_session(url: str, key: str | None, pcm_iter, realtime: bool):
    """Send PCM16 chunks over the WebSocket and print partial/final events."""
    import asyncio
    import websockets  # pip install websockets
    q = query()
    ws_url = url.rstrip("/").replace("https://", "wss://").replace("http://", "ws://") + "/v1/stream" + (q or "?") + (("&" if q else "") + f"key={key}" if key else "")
    async with websockets.connect(ws_url, max_size=None) as ws:
        async def reader():
            finals = []
            async for m in ws:
                j = json.loads(m)
                if j["type"] == "partial":
                    print(f"\r  … {j['text'][-90:]}", end="", flush=True)
                elif j["type"] == "final":
                    finals.append(j["text"])
                    print(f"\r[seg {j['segment']} {j['start_s']:.1f}-{j['end_s']:.1f}s, decode {j['decode_ms']:.0f} ms] {j['text']}")
                    if j.get("keywords"):
                        print("    keywords: " + ", ".join(f"{h['text']} ({h['start_s']:.1f}-{h['end_s']:.1f} s, {h['score']:.2f})" for h in j["keywords"]))
                elif j["type"] == "done":
                    print(f"done: {j['segments']} segments, {j['audio_s']:.1f} s audio")
                    return finals
                elif j["type"] == "error":
                    print("error:", j["error"])
            return finals
        rd = asyncio.create_task(reader())
        t_start = time.perf_counter()
        sent = 0
        for chunk in pcm_iter:
            await ws.send(chunk)
            sent += len(chunk) // 2
            if realtime:  # pace like a live microphone
                target = t_start + sent / 16000.0
                dt = target - time.perf_counter()
                if dt > 0:
                    await asyncio.sleep(dt)
        await ws.send(json.dumps({"type": "end"}))
        return await rd


def pcm_chunks_from_wav(wav: bytes, chunk_ms: int = 100):
    data = wav[44:]
    step = 16000 * 2 * chunk_ms // 1000
    for i in range(0, len(data), step):
        yield data[i:i + step]


def pcm_chunks_from_mic(chunk_ms: int = 100):
    if not shutil.which("ffmpeg"):
        sys.exit("--stream-mic needs ffmpeg")
    dev = ["-f", "avfoundation", "-i", ":0"] if sys.platform == "darwin" else ["-f", "pulse", "-i", "default"]
    p = subprocess.Popen(["ffmpeg", "-v", "error", *dev, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"], stdout=subprocess.PIPE)
    step = 16000 * 2 * chunk_ms // 1000
    print("streaming from microphone, Ctrl-C to stop", file=sys.stderr)
    try:
        while True:
            b = p.stdout.read(step)
            if not b:
                break
            yield b
    except KeyboardInterrupt:
        pass
    finally:
        p.terminate()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=os.environ.get("ASR_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--key", default=os.environ.get("ASR_KEY"))
    ap.add_argument("--model", default=os.environ.get("ASR_MODEL"), help="model name on the server (see GET /v1/models)")
    ap.add_argument("--keywords", default=None, help="keyword boosting: comma-separated entries (models with a CTC head)")
    ap.add_argument("--tau", type=float, default=None, help="threshold for --keywords (per-piece mean log-prob, default -4)")
    ap.add_argument("--mic", type=float, default=None, help="record N seconds from the microphone instead of files")
    ap.add_argument("--json", action="store_true", help="print raw JSON")
    ap.add_argument("--stream-mic", action="store_true", help="live streaming from the microphone over WebSocket (needs ffmpeg + websockets)")
    ap.add_argument("--stream-file", action="store_true", help="stream the given files over WebSocket, paced in real time")
    ap.add_argument("files", nargs="*")
    args = ap.parse_args()
    global MODEL, KEYWORDS, TAU
    MODEL = args.model
    KEYWORDS = args.keywords
    TAU = args.tau
    if args.stream_mic or args.stream_file:
        import asyncio
        if args.stream_mic:
            asyncio.run(stream_session(args.url, args.key, pcm_chunks_from_mic(), realtime=False))
        else:
            for f in args.files:
                print(f"== {f}")
                asyncio.run(stream_session(args.url, args.key, pcm_chunks_from_wav(to_wav16k(f)), realtime=True))
        return
    inputs = [("mic", record_mic(args.mic))] if args.mic else [(f, to_wav16k(f)) for f in args.files]
    if not inputs:
        ap.error("give audio files or --mic N")
    for name, wav in inputs:
        secs = (len(wav) - 44) / 32000.0
        try:
            body, rt = send(args.url, args.key, wav)
        except urllib.error.HTTPError as e:
            print(f"{name}: HTTP {e.code} {e.read().decode(errors='replace')[:200]}")
            continue
        if args.json:
            print(json.dumps(body, ensure_ascii=False))
            continue
        tm = body.get("timing_ms", {})
        print(f"{name}  ({secs:.2f} s audio)")
        print(f"  {body.get('text', '')}")
        if "keywords" in body:
            hits = body["keywords"]
            print("  keywords: " + (", ".join(f"{h['text']} ({h['start_s']:.2f}-{h['end_s']:.2f} s, score {h['score']:.2f})" for h in hits) if hits else "none of the list found")
                  + f" · {tm.get('keywords', 0):.1f} ms")
        print(f"  round-trip {rt:.0f} ms · server {tm.get('total', 0):.0f} ms "
              f"(features {tm.get('features', 0):.1f} / encoder {tm.get('encoder', 0):.1f} / decoder {tm.get('decoder', 0):.1f} / queue {tm.get('queue', 0):.1f}) · {body.get('n_tokens')} tokens")


if __name__ == "__main__":
    main()
