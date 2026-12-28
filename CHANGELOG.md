# Changelog

## Unreleased

- **`--precision int8`.** On request the linear layers run in 8 bits (`i8k.rs`): the weights
  quantised once with a scale per output, every row of an input by itself with a scale and an
  offset, the sums in integers. On a CPU with VNNI and no AMX that is two to nearly three times
  the f32 path (`typhoon-asr-edge` 95 → 227 seconds of sound a second at one thread,
  `typhoon-asr-realtime` 38 → 102, PoopeyASR 47 → 97), about what an AMX machine does by default;
  on the AMX int8 tiles it is 2 to 27 % ahead of bf16. The character error rate over 2,105
  held-out clips stays within a few hundredths of a point for all three models (12.08 against
  12.12 %, 11.26 against 11.25 %, 8.30 against 8.28 %); one transcript in eight or so is written
  differently. The default is unchanged. `typhoon-asr --precision int8 ...`, the same option on
  the server, or `TYPHOON_PRECISION=int8`. [docs/performance.md](docs/performance.md#in-8-bits)
- The decoder's products split across threads by the size of the weight they read (they never
  split before on the f32 path): `typhoon-asr-edge` in f32 at four threads went from 180 to 250
  seconds of sound a second, `typhoon-asr-realtime` from 99 to 110. PoopeyASR's attention reads
  the keys and the values of a head as packed streams, and its first convolution keeps its sums
  in registers: 6 to 7 % faster with AMX, 3 to 5 % in f32. Every transcript is the one before.
- **The f32 path is fast.** An x86-64 CPU without AMX used to multiply through a general-purpose
  library that rearranged every weight on every call. It now runs the engine's own f32 kernels
  over weights packed once (`f32k.rs`), in AVX-512 or in AVX2 with FMA, whichever the CPU has,
  with the attention products on the same kernels and the vector math in the same width. A
  block's rows of x are copied a fixed distance apart before the product, so that the kernel
  reaches them from one moving pointer, and the first block of a product asks for the weights a
  panel ahead ([docs/architecture.md](docs/architecture.md#the-f32-kernels)). On a Sapphire
  Rapids VM with AMX switched off, `typhoon-asr-edge` went from 63 to 179 seconds of sound a
  second at four threads and `typhoon-asr-realtime` from 39 to 99, which is 2.4 and 2.1 times
  NeMo on PyTorch; an AVX2-only build is 2.1 and 1.8 times PyTorch held to AVX2; PoopeyASR is
  1.3 times PyTorch on that path, 1.2 times with AVX2. The f32 transcripts are the ones
  before (500 of 500 clips, both models), and the AMX path of the FastConformer models is as it
  was (1.00 to 1.01 of its speed, the same transcripts).
  On the f32 path the default thread count is one a physical core. `TYPHOON_F32_ISA=avx2` makes
  the engine run as on a CPU without AVX-512. [docs/performance.md](docs/performance.md#without-amx)
- PoopeyASR: GELU is computed 16 (or 8) values at a time with the bits of the scalar code, the
  second front-end convolution goes through the f32 kernel, and so do the attention products.
  With AMX the model went from 76 to 102 seconds of sound a second at one thread and from 203 to
  253 at four.
- **PoopeyASR checkpoints.** The engine runs a second model family, Paxa PoopeyASR by Paxa Labs
  (50.5M parameters, Thai and English, a time span for every syllable), from its model repository
  as downloaded: whole clips, recordings of any length (cut at pauses, as the model's package
  does), the model's own stream in chunks of 640 ms, and its word boost. `transcribe`, `bench`,
  `stream` and `verify` take such a directory, and so does the server on its three endpoints
  (`keywords` are the boost words, `boost_score` their weight; answers carry `syllables`). The
  module (`typhoon_asr::poopey`) is a port of the model's reference code; `verify` checks it
  against that code stage by stage, and on the f32 path the texts are the reference's. Nothing changes for the FastConformer models: their code
  path is the same, and so are their timings. [docs/poopeyasr.md](docs/poopeyasr.md)
- `/v1/models` lists models of both families; the default model may be of either. In the server's
  code the queue carries `Work` (a request or a task) and the WebSocket side of a streaming
  session with an engine thread is `session_engine`.
- The Dockerfile builds on a machine without AVX-512. The default image is compiled for Sapphire
  Rapids, and that flag used to reach the build scripts as well, which then could not run on the
  machine that builds (a laptop, a CI runner, an emulated build). The build now names its target,
  so the flag applies to the engine only.

## 0.1.1

- **One package and new program names.** The engine is the package `typhoon-asr`
  (`engine/crates/typhoon-asr`): the library and, behind the default features `cli` and `server`,
  the two programs, which are now called `typhoon-asr` (it was `typhoon-asr-edge`) and
  `typhoon-asr-server` (it was `typhoon-asr-edge-server`). Their subcommands and flags are
  unchanged; scripts, container images and manifests that name the programs have to follow. The
  package is on [crates.io](https://crates.io/crates/typhoon-asr): one `cargo install typhoon-asr`
  gives both programs, and a project that wants the library alone depends on it with
  `default-features = false`.
- For code: the library is `typhoon_asr` (it was `typhoon_asr_edge`), the three former crates
  (the library, the command line, the server) are gone from the source tree, and one program is
  built with `cargo build -p typhoon-asr --bin <name>`. The examples name the container image
  `typhoon-asr-server`. The models keep their names: `typhoon-asr-edge` is a checkpoint.
- docs/performance.md keeps the comparison with NeMo 2.4.0 and PyTorch 2.8.0 in a section of its
  own, beside the numbers of NeMo 3.0.0.

## 0.1.0

The first public version.

- One engine for the Typhoon ASR FastConformer family: RNN-T checkpoints (`typhoon-asr-realtime`,
  `typhoon-isan-asr-realtime`) and hybrid TDT + CTC checkpoints (`typhoon-asr-edge`,
  `typhoon-asr-edge-streaming`), sized from each model's `config.json`.
- Three numeric paths chosen at start-up: AMX bf16 on Sapphire Rapids and later, Accelerate + NEON
  on Apple Silicon, portable f32 elsewhere.
- Command line: `transcribe`, `bench`, `batch`, `stream`, `spot`, `verify`.
- Server: `/v1/transcribe`, OpenAI-shaped `/v1/audio/transcriptions`, WebSocket `/v1/stream`,
  several models per process, request batching (`--batch`), API keys and session tokens,
  `/healthz`, `/livez`, `/metrics`, graceful drain (`--drain-delay`), a browser test page.
- A request carries at most `--max-audio` seconds of audio (300 by default) and 64 MiB; more is
  answered with 413.
- Streaming sessions are bounded: a silent client is ended after `--stream-idle-timeout` (with the
  final of what it said), a client faster than the engine is made to wait once the session holds
  `--stream-backlog` of undecoded audio, a message is at most 1 MiB, and a server that is asked
  to stop ends its sessions properly when its drain delay is over (`"reason": "shutdown"`). A
  session is closed with the full closing handshake, so its last events reach a client that is
  still sending. `asr_stream_sessions` in `/metrics`.
- A Helm chart (`engine/deploy/helm/typhoon-asr`): Deployment, Service, optional Secret, Ingress,
  autoscaler on the queue depth, PodDisruptionBudget, Prometheus discovery; non-root, read-only
  root filesystem.
- Hybrid checkpoints: per-request keyword boosting (tau-splice and the verified pipeline), patch
  decoding, an adaptive beam, cache-aware streaming.
- Streaming checkpoints trained with several attention contexts: `--att-context L,R` picks the
  look-ahead at load time.
- Keyword verifiers on the base or the extended feature set (span confidence, competition inside
  the request's list, keyword shape, fuzzy presence), shipped for the two edge checkpoints;
  `TYPHOON_KWS_THETA` sets the acceptance thresholds of a deployment. A verifier file records how
  the spotter ran for its training rows, and the engine runs it the same way.
- Tools: checkpoint export, NeMo reference dumps for `verify`, the NeMo baseline, load test,
  clients, verifier fitting, transliterator training, and the scripts behind the benchmark tables
  (`baseline/bench_table.sh`, `bench_table_server.sh`, `bench_table.py`), measured on three
  machines in [docs/performance.md](docs/performance.md).
- Formal checks, run in CI: Lean 4 proofs about the keyword pipeline (the pruning bounds and
  overlap rule of the card recipe's spotter; for the verified pipeline's spotter, the bound in
  front of it, the shape of a spot, and that searching without a waiting limit is the original's
  search; which candidates are written after the verifier), TLA+ models of the thread pool, the
  batched decoder and the two kinds of streaming session.
