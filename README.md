<div align="center">

# typhoon-asr-inference

**Thai speech recognition on plain CPUs.**

A Rust inference engine for the [Typhoon ASR](https://huggingface.co/typhoon-ai/typhoon-asr-edge) models:<br>
no Python or GPU needed, the same accuracy as NeMo, several times faster.

[![CI](https://github.com/pongib/typhoon-asr-inference/actions/workflows/ci.yml/badge.svg)](https://github.com/pongib/typhoon-asr-inference/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/typhoon-asr.svg)](https://crates.io/crates/typhoon-asr)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-1.90%2B-orange.svg)](#quick-start)
[![Platforms](https://img.shields.io/badge/platforms-Linux%20%7C%20macOS-lightgrey.svg)](#status-and-limits)

[Quick start](#quick-start) • [Benchmarks](#benchmarks) • [Models](#models) • [Server](#the-server) • [Keyword boosting](#keyword-boosting) • [Correctness](#correctness) • [Docs](docs/)

</div>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bench-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/bench-light.svg">
    <img alt="Bar chart of the time to transcribe one utterance. typhoon-asr-edge (33M parameters): 6.8 ms with this engine, 52 ms with NeMo. typhoon-asr-realtime (115M parameters): 13.4 ms with this engine, 91 ms with NeMo." src="docs/assets/bench-light.svg" width="760">
  </picture>
</p>
<p align="center">
  <i>Mean time to transcribe one utterance (the first 300 of gs2_bench, 3.7 s each) on a four-core Sapphire Rapids VM, each at its fastest thread count: this engine at eight, NeMo 3.0.0 with PyTorch 2.15.0 at four. Lower is better. <a href="docs/performance.md">Method and every result</a>.</i>
</p>

`typhoon-asr-inference` loads a NeMo checkpoint of the Typhoon ASR FastConformer family and runs
it on the CPU: a library, a command line and a server, written from scratch in Rust. NeMo is the
reference it was built against, and every optimisation since has been held to one rule: the
transcripts must not change.

## Highlights

- **Fast on plain CPUs.** `typhoon-asr-edge` (33M parameters) transcribes a 3.7 s utterance in
  7 ms on four Sapphire Rapids cores — more than seven times as fast as NeMo on the same machine —
  and one 8-vCPU VM answers about 17,000 requests a minute. The 115M `typhoon-asr-realtime` takes
  13 ms and answers about 7,400, or 10,100 with request batching. [Benchmarks](#benchmarks)
- **NeMo's accuracy.** On three public test sets the character error rate is within 0.1 of
  NeMo's, and `verify` checks the engine against NeMo tensor by tensor: mel features, encoder
  activations, decoded tokens. [Correctness](#correctness)
- **More than greedy decoding** for the hybrid TDT + CTC checkpoints (`typhoon-asr-edge` and its
  streaming variant): per-request keyword boosting, patch decoding (a beam's accuracy at close to
  greedy's cost) and cache-aware streaming — a live stream costs under 1 % of one core.
  [Keyword boosting](#keyword-boosting)
- **x86-64 and Apple Silicon.** bf16 kernels on Intel AMX (Sapphire Rapids and later), f32
  kernels in AVX-512 or AVX2 on every other x86-64 CPU — two to three times as fast as NeMo there
  too — Accelerate and NEON on M-series Macs. The path is picked at start-up. On request
  (`--precision int8`) the linear layers run in 8 bits: a CPU with VNNI but no AMX then does what
  an AMX machine does by default, at the same error rate.
  [In 8 bits](docs/performance.md#in-8-bits)
- **A server in the box.** HTTP with an OpenAI-shaped endpoint, WebSocket streaming with partial
  results, several models in one process, request batching, Prometheus metrics, API keys with
  short-lived browser tokens, a test page for the microphone — and a Dockerfile and a Helm chart
  whose pods drain before they stop. [The server](#the-server)
- **Checked beyond tests.** Properties of the keyword pipeline are proved in Lean 4; the thread
  pool, the batched decoder and the streaming sessions are model-checked with TLA+. Both run in
  CI. [Correctness](#correctness)

## Quick start

### Install

With a Rust toolchain (1.90 or newer; [rustup.rs](https://rustup.rs) installs one), one command
builds the engine from [crates.io](https://crates.io/crates/typhoon-asr) and puts two programs on
your `PATH`:

```bash
cargo install typhoon-asr --locked
```

| Program | What it is |
|---|---|
| `typhoon-asr` | the command line: transcribe files, benchmark, check the engine against NeMo |
| `typhoon-asr-server` | the HTTP and WebSocket server, with a test page for the browser |

### Get a model

The programs read a model directory, which is made once from a checkpoint on Hugging Face. This is
the only step that needs Python. The example is `typhoon-asr-edge`, the 33M model:

```bash
# the checkpoint (133 MB) and the export script
HF=https://huggingface.co/typhoon-ai/typhoon-asr-edge
REPO=https://raw.githubusercontent.com/pongib/typhoon-asr-inference/main
curl -L -O $HF/resolve/main/typhoon_asr_edge.nemo
curl -L -O $REPO/engine/tools/export_weights.py

# export it to safetensors + JSON (a few seconds)
pip install torch numpy safetensors sentencepiece pyyaml
python export_weights.py typhoon_asr_edge.nemo models/typhoon-asr-edge

# optional, for keyword boosting: the verifiers fitted for this checkpoint
for f in kws_verifier.json kws_verifier_stage1.json; do
    curl -L -o models/typhoon-asr-edge/$f $REPO/models/typhoon-asr-edge/$f
done
```

With [uv](https://docs.astral.sh/uv/) the export needs no environment of its own:

```bash
uv run --with torch --with numpy --with safetensors --with sentencepiece --with pyyaml \
    python export_weights.py typhoon_asr_edge.nemo models/typhoon-asr-edge
```

The 115M `typhoon-asr-realtime` is exported the same way, into a directory of its own:

```bash
HF=https://huggingface.co/typhoon-ai/typhoon-asr-realtime
curl -L -O $HF/resolve/main/typhoon-asr-realtime.nemo        # 462 MB
python export_weights.py typhoon-asr-realtime.nemo models/typhoon-asr-realtime
```

The streaming checkpoint is best exported into a clone of this repository, whose `models/`
carries the log-mel statistics it streams with: [docs/models.md](docs/models.md).

### Use it

Transcribe files from the command line:

```bash
# 16 kHz mono wav files in, one JSON line per file out (shortened here)
typhoon-asr transcribe --model models/typhoon-asr-edge clip.wav
# {"audio_s":4.4,"file":"clip.wav","text":"มันมาทางซ้ายแล้วก็พุ่งไปทางฝั่งขวามือข้างหน้ารถเขาว่า",...}
```

```bash
# the linear layers in 8 bits (a CPU with VNNI or AMX): about twice as fast without AMX;
# one transcript in eight or so comes out differently, the error rate stays
typhoon-asr --precision int8 transcribe --model models/typhoon-asr-edge clip.wav
```

Or run the server:

```bash
# serves every model directory under models/, one request per worker thread
typhoon-asr-server --models-dir models --workers 4

# from another terminal
curl -s --data-binary @clip.wav localhost:8080/v1/transcribe
# the OpenAI-shaped endpoint; with ffmpeg installed the server takes mp3, m4a, webm ...
curl -s -F file=@talk.mp3 -F model=typhoon-asr-edge \
    localhost:8080/v1/audio/transcriptions
```

`http://localhost:8080/` in a browser is the test page: microphone, files, live streaming. With
several model directories under `models/`, the `model` field picks one per request
(`model=typhoon-asr-realtime` for the 115M model); a request without it gets the first model
loaded, or the one named by `--default-model`.

The command line reads 16 kHz mono PCM wav only (`ffmpeg -i talk.mp3 -ar 16000 -ac 1 clip.wav`
makes one from any recording); the server converts anything ffmpeg can read when `ffmpeg` is
installed.

### Build from source

The repository builds the same two programs, and has what the package leaves out: the tools, the
benchmark scripts, the tracked files of the model directories, the Dockerfile and the Helm chart.

```bash
git clone https://github.com/pongib/typhoon-asr-inference
cd typhoon-asr-inference
cd engine && cargo build --release && cd ..

# the programs are in engine/target/release/
# (export a checkpoint as above, with the clone's engine/tools/export_weights.py)
engine/target/release/typhoon-asr transcribe \
    --model models/typhoon-asr-edge clip.wav
engine/target/release/typhoon-asr-server --models-dir models --workers 4
```

A build in the clone compiles for the CPU of the machine it runs on, and every number on this page
was measured with such a build. `cargo install` compiles for a generic CPU of the platform; the
kernels (AMX and AVX-512, or Accelerate and NEON) are picked at start-up either way. To install a
build for the machine itself:

```bash
RUSTFLAGS="-C target-cpu=native" cargo install typhoon-asr --locked
```

No Thai audio at hand? In the clone, `python baseline/prepare_data.py --sets tvspeech` downloads
570 public test clips to `data/tvspeech/wav/`.

## Benchmarks

The two models of the tables are `typhoon-asr-edge` (33M parameters) and `typhoon-asr-realtime`
(115M).

**Speed.** Mean time to transcribe one utterance of gs2_bench (1,000 utterances of 3.7 s), one
request at a time. *Live streams* is the number of live audio streams that
`typhoon-asr-edge-streaming` keeps up with at once on the machine's compute.

| Machine | 33M | 115M | Live streams |
|---|---:|---:|---:|
| GCP `c3-standard-8`: 4 Sapphire Rapids cores | 6.5 ms | 12.9 ms | 651 |
| GCP `n4-highcpu-16`: 8 Emerald Rapids cores | 5.1 ms | 9.0 ms | 1,438 |
| MacBook Pro: Apple M2 Pro | 11.3 ms | 25.6 ms | 542 |
| *NeMo on the `c3-standard-8`* | *52 ms* | *91 ms* | – |

*Eight threads on the two Xeons and four on the Mac, the fastest setting of each. The Xeons run
the AMX bf16 kernels, the Mac the f32 path on Accelerate. NeMo's row is NeMo 3.0.0 with PyTorch
2.15.0 (fp32) at four threads, its fastest setting, over the first 300 utterances in a session of
2026-12-01, in which the engine took 6.8 ms and 13.4 ms over the same utterances. Live streams are
counted at 0.96 s of look-ahead.*

**Serving.** The HTTP server kept busy by a fixed number of clients, each sending its next request
as soon as the last one is answered (the same utterances). *Requests per minute* is how many the
deployment answers; *response time* is how long one request takes on average, waiting included.

<table>
<thead>
<tr><th rowspan="2">Deployment</th><th colspan="2">Requests per minute</th><th colspan="2">Response time</th></tr>
<tr><th align="right">33M</th><th align="right">115M</th><th align="right">33M</th><th align="right">115M</th></tr>
</thead>
<tbody>
<tr><td>one <code>c3-standard-8</code>: 8 workers, 8 clients</td><td align="right">17,019</td><td align="right">7,389</td><td align="right">28 ms</td><td align="right">64 ms</td></tr>
<tr><td>the same with <code>--workers 4 --batch 8</code>, 64 clients</td><td align="right">18,671</td><td align="right">10,106</td><td align="right">203 ms</td><td align="right">374 ms</td></tr>
<tr><td>GKE: three 4-vCPU pods on one <code>n4-highcpu-16</code>, 12 clients</td><td align="right">29,938</td><td align="right">11,996</td><td align="right">23 ms</td><td align="right">55 ms</td></tr>
<tr><td>MacBook Pro M2 Pro: 4 workers, 4 clients</td><td align="right">11,572</td><td align="right">5,650</td><td align="right">20 ms</td><td align="right">42 ms</td></tr>
</tbody>
</table>

*The second row has 64 clients so that requests queue: batching combines requests that are
waiting, and the time they wait is part of its response time.*

**Accuracy.** Character error rate in percent on three public test sets, beside NeMo's own
decoding of the same checkpoint.

| Model | Decoding | gs2_bench | TVSpeech | thai-contextasr-bench |
|---|---|---:|---:|---:|
| 33M | NeMo, greedy | 6.57 | 8.37 | 9.59 |
| 33M | this engine, patch decoding (the default) | **6.29** | **8.08** | **9.36** |
| 115M | NeMo, greedy | 5.54 | 8.27 | 10.37 |
| 115M | this engine, greedy | 5.49 | 8.34 | 10.36 |

Greedy decoding of `typhoon-asr-edge` with this engine gives 6.61 on gs2_bench; patch decoding
is what lowers it. A loaded 33M model takes about 0.4 GB of memory and a 115M model about 0.9 GB.
Measured on 2026-11-26, one session per machine with nothing else running; NeMo's numbers are
NeMo 3.0.0 with PyTorch 2.15.0, measured on 2026-12-01. Per-thread tables, long-form audio,
streaming latency, the comparison with NeMo 2.4.0 that the technical report quotes, and how to
reproduce all of it: [docs/performance.md](docs/performance.md).

## Models

| Checkpoint | Parameters | Encoder | Head |
|---|---:|---|---|
| [`typhoon-asr-edge`](https://huggingface.co/typhoon-ai/typhoon-asr-edge) | 33M | FastConformer, 16 layers × 256 | TDT + CTC |
| [`typhoon-asr-edge-streaming`](https://huggingface.co/typhoon-ai/typhoon-asr-edge-streaming) | 33M | the same, causal, with chunked attention | TDT + CTC |
| [`typhoon-asr-realtime`](https://huggingface.co/typhoon-ai/typhoon-asr-realtime) | 115M | FastConformer, 17 layers × 512 | RNN-T |
| [`typhoon-isan-asr-realtime`](https://huggingface.co/typhoon-ai/typhoon-isan-asr-realtime) | 115M | the same, fine-tuned for the Isan dialect | RNN-T |
| [`paxa-poopeyasr-50m`](https://huggingface.co/paxalabs/paxa-poopeyasr-50m) | 50.5M | Transformer, 8 layers × 384, then 10 × 512 | CTC |

The first four checkpoints are [typhoon-ai](https://huggingface.co/typhoon-ai)'s on Hugging Face,
and each is verified against NeMo — the streaming one in all three of its modes: 0.96 s or 0.48 s
of look-ahead, or full context. The fifth is Paxa Labs' model, of another architecture (blocks
over the frames, then over the syllables, then the characters of each syllable) and verified
against its own reference code: [PoopeyASR](#poopeyasr) below.

The engine sizes everything from a model's `config.json`, so one binary serves every checkpoint of
the family and a server can hold several at once. The two edge checkpoints have a TDT transducer
head plus a CTC head (NeMo's `EncDecHybridRNNTCTCBPEModel`), which is what unlocks keyword
boosting, patch decoding and chunk-by-chunk streaming. The two 115M checkpoints are RNN-T models:
those features need the CTC head and therefore do nothing for them. Other checkpoints of these
architectures load the same way. Exporting, the files of a
model directory and how to check a checkpoint of your own: [docs/models.md](docs/models.md).

The checkpoints are not part of this repository; they have their own licence and terms of use
(see their model cards).

### PoopeyASR

The engine also runs [Paxa PoopeyASR](https://huggingface.co/paxalabs/paxa-poopeyasr-50m) by Paxa
Labs, a 50.5M-parameter model of another architecture for Thai and English that gives a time span
for every syllable: whole clips, recordings of any length, the model's own 640 ms stream and its
word boost, from the same command line and the same server. The model repository is read as it is
downloaded, without an export step.

```bash
hf download paxalabs/paxa-poopeyasr-50m config.json model.safetensors \
    --local-dir models/paxa-poopeyasr-50m
typhoon-asr transcribe --model models/paxa-poopeyasr-50m --keywords 'ferdinando' clip.wav
```

The module is a port of the model's reference code and is checked against it the way the
FastConformer path is checked against NeMo: on the f32 path every activation agrees to float
precision and the texts are the reference's.

Seconds of sound read per second of work on the GCP `c3-standard-8` of the tables above, over 500
clips of 5 s, one after another; PyTorch is the model's own code in fp32, run on the same machine:

| Threads | PyTorch | AMX bf16 (the default) | f32, no AMX | int8, no AMX |
|---:|---:|---:|---:|---:|
| 1 | 34.9 | **109.1** | 47.4 | 96.8 |
| 4 | 108.0 | **269.1** | 140.5 | 259.5 |

What is supported, the answers of the server, the checks and the timings:
[docs/poopeyasr.md](docs/poopeyasr.md).

## The server

| Endpoint | What it does |
|---|---|
| `POST /v1/transcribe` | a wav body or a multipart `file` in, the transcript out |
| `POST /v1/audio/transcriptions` | OpenAI-shaped: `file` + `model` in, `{"text": ...}` out |
| `GET /v1/stream` | WebSocket: PCM16 frames in, `partial` and `final` events out |
| `GET /v1/models` | the loaded models: heads, size, keyword boosting or not |
| `POST /v1/session` | the master key in, a short-lived token for a browser out |
| `GET /healthz` `/livez` `/metrics` | readiness, liveness, Prometheus metrics |
| `GET /` | the test page: microphone, files, live streaming |

A request runs on one worker thread: `--workers` of them run at once, and every worker serves
every model. Started with `--batch N`, a worker that finds requests waiting takes several through
the engine together, which reads the weights once for all of them: each answer is still bit for
bit the one the request would get alone, and nothing changes until requests queue. Every field of
every endpoint (`model`, `keywords`, `tau`, word timestamps, the events of a stream) is in
[docs/api.md](docs/api.md).

A [Dockerfile](engine/deploy/Dockerfile) and a [Helm chart](engine/deploy/helm/typhoon-asr) come
with it:

```bash
# the image bakes in the exported models under models/
docker build -f engine/deploy/Dockerfile -t REGISTRY/typhoon-asr-server:0.1.2 .
helm install asr engine/deploy/helm/typhoon-asr --namespace speech --create-namespace \
    --set image.repository=REGISTRY/typhoon-asr-server --set image.tag=0.1.2 \
    --set apiKey.value="$KEY"
```

The chart runs the server as a non-root user on a read-only root filesystem, scales it on its
queue depth and lets a pod drain before it stops. On GKE, under 24 keep-alive HTTP clients and
30 live streams, two rolling updates, a scale-down and a node drain went by without one failed
request in 135,000 and without a streaming session cut. Sizing, autoscaling and what those tests
found: [docs/deployment.md](docs/deployment.md).

## As a library

The command line and the server are thin layers over the library of the same package. In another
Rust project, with the two programs' own dependencies left out:

```toml
[dependencies]
typhoon-asr = { version = "0.1", default-features = false }
```

```rust
use std::path::Path;
use typhoon_asr::{read_wav_16k, Model};

let model = Model::load(Path::new("models/typhoon-asr-edge"))?;
let samples = read_wav_16k(Path::new("clip.wav"))?; // or any mono f32 samples at 16 kHz
let transcript = model.transcribe(&samples)?;
println!("{}", transcript.text); // also: tokens, frames, timing
```

[`examples/transcribe.rs`](engine/crates/typhoon-asr/examples/transcribe.rs) is the complete
program, with the allocator and thread-pool set-up a binary should do
(`cargo run --release --example transcribe -- ../models/typhoon-asr-edge clip.wav` from
`engine/`). A `Model` is loaded once and shared between threads. The engine's own thread pool
serves one transcription at a time, and transcriptions that overlap run on their caller's thread —
so a server that wants one thread per request calls `pool::init(1)` at start, as the bundled one
does, and a program that transcribes one file at a time lets the pool use every core.

## Keyword boosting

For a checkpoint with a CTC head, a request may carry a list of names it expects to hear:

```bash
curl -s -F file=@clip.wav -F model=typhoon-asr-edge \
     -F $'keywords=Typhoon\nLinux = ลินุกซ์ | ลีนุกซ์' localhost:8080/v1/transcribe
# {"text": "เซิร์ฟเวอร์ของเรารันบนLinuxทั้งหมดครับ",
#  "keywords": [{"text": "Linux", "spoken": "ลินุกซ์",
#                "start_s": 1.76, "end_s": 2.16, "score": 0.76}], ...}
```

An entry is the text to write, optionally with the forms it is said in (`text = spoken | spoken`):
a name written in Latin script and pronounced in Thai is spotted by its Thai spelling and written
the way the list spells it. Two pipelines are built in: the plain *tau-splice* on the CTC head, and
a *verified* pipeline that adds Latin-to-Thai aliases, a spotter that tolerates a misheard
character, and a small gradient-boosted verifier that judges every candidate before it is written.
A list of 50 entries costs from a few milliseconds per request to about 20 ms when several entries
resemble the audio; the path without a list is unchanged.
On a public benchmark of names the checkpoints were never tuned for, a 50-entry list that contains
the spoken names lifts their recall from 31 % to 86 % with `typhoon-asr-edge` (81.5 % without the
optional transliterator), and 2 in 10,000 entries that were not said get written.
[docs/keyword-boosting.md](docs/keyword-boosting.md)

## Correctness

The engine is developed against NeMo as the reference:

```bash
# in an environment with NeMo 2.4.0: dump activations and decoded tokens for a few clips
python engine/tools/dump_reference.py --nemo typhoon_asr_edge.nemo \
    --manifest data/gs2_bench/manifest.jsonl --n 4 --out engine_ref/typhoon-asr-edge
# compare the engine with the dumps, tensor by tensor
engine/target/release/typhoon-asr verify \
    --model models/typhoon-asr-edge --ref engine_ref/typhoon-asr-edge
# ... ALL MATCH
```

Against those dumps the f32 paths match NeMo's activations to float precision and decode NeMo's
tokens; the AMX path rounds the weights and inputs of its linear layers to bf16, which flips a
near-tie on a few percent of utterances and moves CER by at most 0.02 either way. Every
optimisation is held to "the transcripts did not change".

The dumps are made with NeMo 2.4.0 because NeMo 2.5 changed how the log-mel features are computed
at the two ends of an utterance (zero instead of reflected padding, one frame fewer counted at
the end), and the engine computes them the earlier way. Against NeMo 3.0.0 its features
therefore differ by about 1 % and a share of the transcripts are not the same string (10 % of
gs2_bench for the 33M model and 3 % for the 115M one, more of the long utterances), while the
character error rate stays within 0.1 on every set: the table under [Benchmarks](#benchmarks) is
against NeMo 3.0.0.

| What is claimed | How it is checked |
|---|---|
| The engine computes what NeMo computes | `verify`: mel features, every encoder layer and both heads' tokens against NeMo 2.4.0's, tensor by tensor |
| A change does not move the transcripts | every build is compared with the one before it, utterance by utterance, over three public test sets |
| The pruning in front of the keyword spotters never drops a spot the full search would keep; after the verifier only candidates over their threshold are written, never two on one frame | Lean 4 proofs, no `sorry` ([formal/lean](formal/lean)) |
| The thread pool loses no wake-up, the batched decoder strands no request, a streaming session delivers its events in order and always ends | TLA+ models checked with TLC, each with deliberately broken variants that must fail ([formal/tla](formal/tla)) |
| The server holds up as a deployment | end-to-end tests of the server binary, and the Helm chart under load on a cluster ([docs/deployment.md](docs/deployment.md)) |

Details, and what the Lean and TLA+ models cover and leave open:
[docs/verification.md](docs/verification.md), [formal/README.md](formal/README.md).

## How it is fast

The short version, with the long one in [docs/architecture.md](docs/architecture.md):

- Matrix products run on AMX tiles in bf16, with weights pre-packed into the tile layout and every
  tile on a cache-line boundary (a misaligned tile loads 6.5× slower). Without AMX they run on
  the engine's own f32 kernels, or in 8 bits on VNNI, where one instruction does the work of four
  f32 ones.
- What bounds the engine is memory, not arithmetic — one core cannot pull weights from L3 and DRAM
  as fast as the tiles can multiply them — so the work went into reading every weight once: fused
  epilogues, a feed-forward module that never materialises its hidden matrix, per-token decoder
  work precomputed for the whole vocabulary, and batches that share one pass over the weights.
- The transducer decode consumes blank frames in blocks, so the joint network is one small product
  per emitted token instead of one per frame.
- A fork-join pool whose workers spin while the engine is busy: a transcription is ~200 parallel
  regions of tens of microseconds, too short for a pool that parks its threads.

<details>
<summary><b>Repository layout</b></summary>

- [`engine/`](engine): the Rust workspace
  - [`crates/typhoon-asr`](engine/crates/typhoon-asr): the one package — the library (front end,
    encoder, decoders, keyword boosting, kernels) in `src/`, and in `src/bin/` the two programs:
    the `typhoon-asr` command (`transcribe`, `bench`, `batch`, `stream`, `spot`, `verify`)
    and `typhoon-asr-server`, the HTTP and WebSocket server, with its test page
  - [`tools/`](engine/tools): `export_weights.py`, `dump_reference.py`, the load test, clients,
    keyword tools
  - [`deploy/`](engine/deploy): the Dockerfile, the Helm chart and plain Kubernetes manifests
- [`baseline/`](baseline): the NeMo baseline, CER metrics, the benchmark scripts and the script
  that fetches the public test sets
- [`models/`](models): one directory per exported model; configs, vocabularies and keyword
  verifiers of the public checkpoints are tracked
- [`formal/`](formal): Lean 4 proofs and TLA+ specifications
- [`docs/`](docs): [models](docs/models.md), [api](docs/api.md),
  [keyword boosting](docs/keyword-boosting.md), [performance](docs/performance.md),
  [architecture](docs/architecture.md), [deployment](docs/deployment.md),
  [verification](docs/verification.md)

</details>

## Status and limits

- Built for the Typhoon ASR family: NeMo FastConformer encoders with 8× depthwise-striding
  subsampling, a BPE vocabulary, and an RNN-T or hybrid TDT + CTC head. It is not a general NeMo
  runtime; another architecture needs code. One other architecture has that code: PoopeyASR
  ([docs/poopeyasr.md](docs/poopeyasr.md)), without the features that are built on a transducer
  (keyword pipelines, patch and beam decoding, batching).
- Greedy decoding for RNN-T checkpoints (what the model cards report); beam and patch decoding
  exist for hybrid checkpoints.
- The encoder attends over the whole utterance, so the cost of one pass grows faster than the
  audio. The server takes up to five minutes of audio per request (`--max-audio`); send longer
  recordings as segments, or stream them (the WebSocket endpoint segments at pauses by itself).
- Linux and macOS. The AMX path needs Linux 5.16 or newer on Sapphire Rapids or later; other x86-64
  CPUs take the f32 kernels (AVX-512, or AVX2 with FMA), two to three times slower than AMX and
  still ahead of PyTorch ([docs/performance.md](docs/performance.md#without-amx)), or, with
  `--precision int8` on a CPU that has VNNI, the int8 kernels, about as fast as AMX. Linux on ARM
  takes a portable f32 path that is correct and not tuned. Windows is untested.
- Version 0.x: command-line flags and JSON fields may still change.

## Contributing

Bug reports and pull requests are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md) for how changes
are checked (in short: `cargo test`, and the transcripts must not move).

## Licence and acknowledgements

The code is licensed under the [Apache License 2.0](LICENSE).

The models are the work of the Typhoon team; the engine follows the reference implementation of
their architecture in [NVIDIA NeMo](https://github.com/NVIDIA/NeMo) and is checked against it. The
verified keyword-boosting pipeline is a Rust port of a Python reference pipeline written by the
model's authors.

The PoopeyASR module is a Rust port of the reference inference code of
[Paxa PoopeyASR](https://github.com/paxalabs/paxa-poopeyasr) by Paxa Labs (Apache License 2.0),
credited in [NOTICE](NOTICE). Its weights are Paxa Labs' and are published under CC BY-SA 4.0;
they are not part of this repository.

## Citation

The engine and the Typhoon ASR Edge models are described in a technical report. If you use them,
please cite it:

```bibtex
@misc{typhoonasredge2026,
  title         = {Typhoon ASR Edge: A 33M-Parameter Thai Speech Recognition Model
                   with Decode-Time Keyword Boosting},
  author        = {Sirichotedumrong, Warit and Na-Thalang, Adisai and
                   Wani, Shah Faisal and Samutsin, Tanawin and
                   Sripaisarnmongkol, Sittipong},
  year          = {2026},
  eprint        = {2611.39339},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.39339}
}
```

`typhoon-asr-realtime` has a report of its own, *Typhoon ASR Real-time: FastConformer-Transducer
for Thai Automatic Speech Recognition* ([arXiv:2601.13044](https://arxiv.org/abs/2601.13044)); its
model card carries the BibTeX entry.
