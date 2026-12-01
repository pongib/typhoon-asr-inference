# Changelog

## 0.1.1

- The engine is one package, `typhoon-asr` (`engine/crates/typhoon-asr`): the library and, behind
  the default features `cli` and `server`, the two programs. One `cargo install typhoon-asr`
  gives `typhoon-asr-edge` and `typhoon-asr-edge-server`; a project that wants the library alone
  depends on it with `default-features = false`. The programs, their names and their flags are
  unchanged. What changes for code: the library is `typhoon_asr` (it was `typhoon_asr_edge`), the
  crates `typhoon-asr-edge`, `typhoon-asr-edge-cli` and `typhoon-asr-edge-server` are gone from
  the source tree, and a build of one program is `cargo build -p typhoon-asr --bin <name>`.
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
