# Performance

Two kinds of tables. [By machine and model](#by-machine-and-model) is one session per machine on
2026-11-26 with the code of this repository: three machines, three checkpoints, the command line
and the server. The sections after it are the detailed measurements made on one machine type
while the engine was being developed (October and November 2026): first
[the 33M edge checkpoints](#the-33m-edge-checkpoints), then
[`typhoon-asr-realtime`](#the-115m-checkpoint) (115M parameters, RNN-T), with which most of the
thread and server measurements were made. The baseline is the reference stack on the same
machine: NeMo 3.0.0 with PyTorch 2.15.0 on its CPU, measured on 2026-12-01 in one session with the
engine. The numbers with NeMo 2.4.0 and PyTorch 2.8.0, the versions behind the comparison in the
technical report, are [kept in a section of their own](#with-nemo-240-and-pytorch-280).

## Setup

**Machine** of the detailed sections: one GCP `c3-standard-8`, Intel Xeon Platinum 8481C (Sapphire
Rapids), 4 physical cores / 8 vCPUs, 2 MB of L2 per core, AMX. Nothing else running. The engine was
built on the machine (`target-cpu=native`) and ran its AMX bf16 path.

**Data.** Three public test sets ([`baseline/prepare_data.py`](../baseline/prepare_data.py) fetches
them):

| set | utterances | mean length | what it is |
|---|---|---|---|
| gs2_bench | 1,000 | 3.7 s | the gigaspeech2-typhoon accuracy set of the Typhoon ASR report |
| TVSpeech | 570 | 23.7 s | long-form video speech, the report's robustness set |
| thai-contextasr-bench | 2,062 | 9.9 s | the benchmark's `none` condition, i.e. plain transcription |

**CER** is the micro character error rate after NFC, unifying the two spellings of SARA AM,
lower-casing and removing whitespace and punctuation (`cer_norm` of
[`baseline/asr_metrics.py`](../baseline/asr_metrics.py)); the same code scores both engines.

**Latency** is one request at a time over the whole set (batch 1), timed inside the engine from
samples to text. **Throughput** is the HTTP server with single-threaded workers and
[`engine/tools/loadtest.py`](../engine/tools/loadtest.py) on the same machine: *closed loop* = N
clients each sending the next request as soon as the previous one is answered, *open loop* =
Poisson arrivals at a fixed rate.

## By machine and model

Measured on 2026-11-26 with the code of this repository, each machine in one session with nothing
else on it: [`baseline/bench_table.sh`](../baseline/bench_table.sh) for the command line (every
utterance of a set, one request at a time) and
[`baseline/bench_table_server.sh`](../baseline/bench_table_server.sh) for the server (clients on
the same machine).

| machine | CPU | how the engine was built and ran |
|---|---|---|
| GCP `c3-standard-8` | Intel Xeon Platinum 8481C (Sapphire Rapids), 4 cores / 8 vCPUs | built on the machine (`target-cpu=native`); AMX bf16 path |
| GCP `n4-highcpu-16`, a GKE node | Intel Xeon Platinum 8581C (Emerald Rapids), 8 cores / 16 vCPUs | the server's container image (`target-cpu=sapphirerapids`), in a pod that had the node to itself; AMX bf16 path |
| MacBook Pro | Apple M2 Pro, 6 performance + 4 efficiency cores, macOS 27.2 | built with no flags; f32 through Accelerate and NEON |

**GCP `c3-standard-8`** — mean ms per gs2_bench utterance (p99)

| model | 1 thread | 2 threads | 4 threads | 8 threads | TVSpeech | contextasr |
|---|---:|---:|---:|---:|---:|---:|
| `typhoon-asr-edge` | 15.8 (34) | 10.6 (21) | 6.9 (14) | 6.5 (13) | 40.4 | 16.3 |
| `typhoon-asr-edge-streaming` | 15.3 (32) | 11.5 (23) | 7.0 (13) | 6.7 (13) | 39.6 | 16.4 |
| `typhoon-asr-realtime` | 33.6 (66) | 23.2 (43) | 13.6 (26) | 12.9 (25) | 80.1 | 32.6 |

**GCP `n4-highcpu-16` (a GKE node)** — mean ms per gs2_bench utterance (p99)

| model | 1 thread | 2 threads | 4 threads | 8 threads | 16 threads | TVSpeech | contextasr |
|---|---:|---:|---:|---:|---:|---:|---:|
| `typhoon-asr-edge` | 15.2 (32) | 10.8 (23) | 6.6 (14) | 5.1 (10) | 5.8 (17) | 33.2 | 12.9 |
| `typhoon-asr-edge-streaming` | 15.7 (34) | 11.0 (24) | 6.9 (14) | 5.3 (10) | 5.8 (14) | 33.0 | 13.0 |
| `typhoon-asr-realtime` | 35.1 (71) | 21.9 (45) | 12.5 (26) | 9.0 (18) | 9.8 (30) | 61.3 | 23.2 |

**MacBook Pro, M2 Pro** — mean ms per gs2_bench utterance (p99)

| model | 1 thread | 2 threads | 4 threads | TVSpeech | contextasr |
|---|---:|---:|---:|---:|---:|
| `typhoon-asr-edge` | 13.1 (25) | 12.0 (22) | 11.3 (21) | 63.6 | 27.0 |
| `typhoon-asr-edge-streaming` | 13.4 (24) | 12.0 (23) | 11.6 (21) | 62.5 | 28.0 |
| `typhoon-asr-realtime` | 27.3 (53) | 25.8 (47) | 25.6 (46) | 123.4 | 57.4 |

**CER (%) by machine** — gs2_bench / TVSpeech / thai-contextasr-bench

| model | c3-standard-8 (AMX) | n4-highcpu-16 (AMX) | M2 Pro (f32) |
|---|---|---|---|
| `typhoon-asr-edge` | 6.29 / 8.08 / 9.36 | 6.29 / 8.08 / 9.36 | 6.27 / 8.07 / 9.35 |
| `typhoon-asr-edge-streaming` | 7.15 / 9.54 / 9.83 | 7.15 / 9.54 / 9.83 | 7.14 / 9.52 / 9.82 |
| `typhoon-asr-realtime` | 5.49 / 8.34 / 10.36 | 5.49 / 8.34 / 10.36 | 5.47 / 8.37 / 10.35 |

**Live streams** — audio seconds decoded per second of wall time, one thread per stream

| machine | streams at once | look-ahead 0.96 s | look-ahead 0.48 s | 0.96 s, 23.7 s utterances |
|---|---:|---:|---:|---:|
| c3-standard-8 | 16 | 651 | 520 | 441 |
| n4-highcpu-16 | 32 | 1,438 | 1,197 | 938 |
| MacBook Pro M2 Pro | 8 | 542 | 370 | 476 |

**Server** — closed loop over gs2_bench: requests per minute, and the mean latency of a request (p99)

| machine | model | workers | batch | clients | requests per minute | mean ms (p99) |
|---|---|---:|---:|---:|---:|---:|
| c3-standard-8 | `typhoon-asr-edge` | 8 | 1 | 8 | 17,019 | 28 (57) |
| c3-standard-8 | `typhoon-asr-edge` | 8 | 1 | 16 | 17,569 | 54 (88) |
| c3-standard-8 | `typhoon-asr-edge` | 8 | 1 | 64 | 17,595 | 216 (252) |
| c3-standard-8 | `typhoon-asr-edge` | 4 | 8 | 64 | 18,671 | 203 (258) |
| c3-standard-8 | `typhoon-asr-realtime` | 8 | 1 | 8 | 7,389 | 64 (132) |
| c3-standard-8 | `typhoon-asr-realtime` | 8 | 1 | 16 | 7,525 | 126 (199) |
| c3-standard-8 | `typhoon-asr-realtime` | 8 | 1 | 64 | 7,524 | 505 (587) |
| c3-standard-8 | `typhoon-asr-realtime` | 4 | 8 | 64 | 10,106 | 374 (467) |
| MacBook Pro M2 Pro | `typhoon-asr-edge` | 4 | 1 | 4 | 11,572 | 20 (42) |
| MacBook Pro M2 Pro | `typhoon-asr-edge` | 4 | 1 | 8 | 12,123 | 39 (83) |
| MacBook Pro M2 Pro | `typhoon-asr-realtime` | 4 | 1 | 4 | 5,650 | 42 (100) |
| MacBook Pro M2 Pro | `typhoon-asr-realtime` | 4 | 1 | 8 | 5,666 | 83 (182) |
| three 4-vCPU pods on one n4-highcpu-16 | `typhoon-asr-edge` | 4 each | 1 | 12 | 29,938 | 23 (53) |
| three 4-vCPU pods on one n4-highcpu-16 | `typhoon-asr-edge` | 4 each | 1 | 24 | 33,075 | 41 (77) |
| three 4-vCPU pods on one n4-highcpu-16 | `typhoon-asr-realtime` | 4 each | 1 | 12 | 11,996 | 55 (118) |
| three 4-vCPU pods on one n4-highcpu-16 | `typhoon-asr-realtime` | 4 each | 1 | 24 | 13,130 | 99 (201) |

**NeMo on the c3-standard-8** — NeMo 3.0.0 with PyTorch 2.15.0 (fp32) and the engine in one
session on 2026-12-01: mean ms per utterance over the first 300 of gs2_bench, the median of three
rounds in which the two alternate

| model | threads | NeMo | this engine | × |
|---|---:|---:|---:|---:|
| `typhoon-asr-edge` | 1 | 113.1 | 15.5 | 7.3 |
| `typhoon-asr-edge` | 4 | 51.8 | 7.0 | 7.5 |
| `typhoon-asr-edge` | 8 | 56.2 | 6.8 | 8.3 |
| `typhoon-asr-realtime` | 1 | 230.0 | 35.0 | 6.6 |
| `typhoon-asr-realtime` | 4 | 91.4 | 13.7 | 6.7 |
| `typhoon-asr-realtime` | 8 | 101.8 | 13.4 | 7.6 |

NeMo is fastest at four threads, one per physical core. Each at its fastest setting, the engine
is 7.6 times as fast for the 33M model and 6.8 times for the 115M. As eight single-threaded
processes under concurrent load NeMo answered 1,904 requests per minute with the 33M model (mean
latency 243 ms) and 1,042 with the 115M (446 ms); the engine's server answered 16,917 and 7,337 in
that session (8 workers, 8 clients).

Peak resident memory of the server under these loads on the `c3-standard-8`: 0.37 to 0.42 GB with
the 33M model, 1.19 GB with the 115M.

Reading the tables:

- The two AMX machines differ in more than their generation: the Sapphire Rapids VM has four
  2.7 GHz cores, the Emerald Rapids node eight 2.1 GHz cores and a container between the engine
  and them. One thread is a little faster on the first; the second wins once its extra cores are
  used. Threads beyond the physical cores gain little or lose (`typhoon-asr-edge`: 6.5 ms at eight
  threads against 6.9 ms at four on the four cores; 5.8 ms at sixteen against 5.1 ms at eight on
  the eight): the hyper-threads of a core share its one AMX unit.
- The AMX path rounds to bf16 and the Mac's path is f32: the two stay within 0.03 of each other
  on every set. Against NeMo 3.0.0 the greedy decode is within 0.1 on every set
  ([Accuracy](#accuracy)); for `typhoon-asr-edge` the table has its default, patch decoding, and
  its greedy decode gives 6.61 on gs2_bench.
- `typhoon-asr-edge-streaming` is listed here as a one-shot decode in its default attention
  context with patch decoding, which is what `/v1/transcribe` gives; its CER as a live stream is
  in [the section on the edge checkpoints](#the-33m-edge-checkpoints).
- The Kubernetes rows are the Helm chart's defaults behind an internal load balancer, with the
  clients on another machine of the same network: three 4-vCPU pods that the scheduler had put on
  one node, where they share its L3 and its memory bandwidth
  ([deployment.md](deployment.md#sizing) has what packing costs).
- NeMo's latency is measured over the first 300 utterances in a session of its own, so the last
  table gives the engine's time over the same 300 in that session. The VM was two to three
  percent slower that day than in the session of the tables above.

## Accuracy

The detailed tables from here on were made on `c3-standard-8` machines while the engine was being
developed. Greedy decoding on the AMX path beside NeMo 3.0.0 with PyTorch 2.15.0, which transcribes
in batches of 16; CER in percent.

`typhoon-asr-edge`:

| set | NeMo | this engine | transcripts identical to NeMo's |
|---|---|---|---|
| gs2_bench | 6.57 | 6.61 | 89.8 % |
| TVSpeech | 8.37 | 8.40 | 64.6 % |
| thai-contextasr-bench | 9.59 | 9.62 | 84.1 % |

`typhoon-asr-realtime`:

| set | NeMo | this engine | transcripts identical to NeMo's |
|---|---|---|---|
| gs2_bench | 5.54 | 5.49 | 96.9 % |
| TVSpeech | 8.27 | 8.34 | 83.2 % |
| thai-contextasr-bench | 10.37 | 10.36 | 91.1 % |

Two things make a transcript differ from NeMo's:

- **The log-mel front end.** NeMo 2.5 changed how it computes the features at the two ends of an
  utterance: the signal is padded with zeros instead of its reflection, and one frame fewer counts
  at the end. The engine computes them the earlier way. Against the reference dumps of NeMo 2.4.0
  `verify` matches every intermediate tensor and the decoded tokens on both the AMX and the f32
  path; against NeMo 3.0.0 the features differ by about 1 %, nearly all of it in the first frame
  and the last. NeMo 3.0.0 and NeMo 2.4.0 themselves give the same transcript for 89.2 % of
  gs2_bench with the 33M model and for 96.8 % with the 115M.
- **bf16 on the AMX path.** Rounding tips greedy decisions between two nearly equal tokens the
  other way on about one percent of short utterances and moves CER by at most 0.02 in either
  direction. The f32 path of a MacBook does not round.

A long utterance differs as soon as one of its characters does, which is why TVSpeech (23.7 s per
utterance) has the smallest share of identical transcripts and still an error rate within 0.1.

## The 33M edge checkpoints

[`typhoon-asr-edge`](https://huggingface.co/typhoon-ai/typhoon-asr-edge) and
[`typhoon-asr-edge-streaming`](https://huggingface.co/typhoon-ai/typhoon-asr-edge-streaming): a
16 × 256 encoder with a TDT and a CTC head. Measured in November 2026 on the same machine type;
NeMo's numbers are NeMo 3.0.0 with PyTorch 2.15.0 on its CPU in fp32 (2026-12-01, batches of 16);
CER as defined above.

`typhoon-asr-edge`:

| | gs2_bench | TVSpeech |
|---|---|---|
| CER, NeMo, greedy | 6.57 | 8.37 |
| CER, this engine, greedy: f32 path / AMX path | 6.63 / 6.61 | 8.41 / 8.40 |
| greedy transcripts identical to NeMo's, AMX path | 89.8 % | 64.6 % |
| CER, this engine, patch decoding (the default) | **6.29** | **8.08** |
| one request, 8 threads: greedy / patch decoding | 6.3 / 6.7 ms | 36.6 / 40.2 ms |
| one request, 1 thread, patch decoding | 15.2 ms | |

The differences to NeMo 3.0.0 come from the log-mel front end, which the engine computes the way
NeMo did up to 2.4 ([Accuracy](#accuracy)), and from NeMo's batching. With that front end on both
sides and one utterance at a time — NeMo 2.4.0 against the engine's f32 path — every greedy
transcript of both sets is the same, also for the streaming checkpoint in each of its three
attention contexts (1,570 of 1,570 each). Patch decoding is what a hybrid checkpoint decodes with
unless `--patch off` is given.

`typhoon-asr-edge-streaming` as a stream (`typhoon-asr stream`: packets of 100 ms, one thread
per stream, fixed log-mel statistics, the greedy tokens as they come):

| | look-ahead 0.96 s (`130,12`, the default) | look-ahead 0.48 s (`70,6`) |
|---|---|---|
| chunk | 1.04 s | 0.56 s |
| CER gs2_bench / TVSpeech | 7.51 / 10.05 | 8.37 / 11.43 |
| text equal to the one-shot decode, 300 gs2_bench utterances | 297 | 299 |
| a token is final after (mean / 90th percentile) | 0.42 / 0.82 s | 0.21 / 0.44 s |
| compute per chunk, mean / maximum | 6.9 / 11.7 ms | 5.6 / 8.0 ms |
| compute per second of audio | 0.8 % of one core | 1.1 % |
| real-time streams on the 8 vCPUs, 8 / 16 / 32 streams at once | 640 / 633 / 635 | 498 / 504 / 497 |
| the same with 23.7 s utterances, 8 at once | 429 | 413 |

Text that has been emitted never changed in any of these runs. The capacity rows are compute
alone — `stream --concurrency N` divides the audio it decoded by the wall time — so a server has
that much to spend on streams before the WebSocket and the voice activity detection take their
share. A loaded 33M model takes about 0.4 GB of resident memory (measured on a MacBook: 371–398 MB
while streaming).

Keyword boosting, per request with a 50-entry list on the 2,062 utterances of thai-contextasr-bench
(`bias@50`, 9.9 s per utterance), from the engine's profiler: spotting the entries takes 4.2 ms and
the evidence for the four candidates per request that reach the verifier 15.4 ms, of which the
extended features are 0.15 ms — 20 ms in all for `typhoon-asr-edge` and 21.5 ms for the streaming
checkpoint. The benchmark is hard on purpose: every list is
built to resemble its utterance, and every request brings a list the process has not seen, whose
Latin entries are transliterated once (another 27 ms here; cached per entry afterwards).

## The 115M checkpoint

[`typhoon-asr-realtime`](https://huggingface.co/typhoon-ai/typhoon-asr-realtime): a 17 × 512
encoder with an RNN-T head. Most of the thread and server measurements were made with it, in
October and November 2026 on the same machine type.

### One request at a time

gs2_bench, mean milliseconds per utterance (p99 in brackets):

| threads | this engine |
|---|---|
| 1 | **33.6** (66) |
| 2 | 22.9 (43) |
| 4 | 13.4 (26) |
| 8 | **13.0** (25) |

Four physical cores are where it stops scaling: the hyper-threads share the one AMX unit of their
core. NeMo on the same machine takes 230 ms at one thread, 91 ms at four and 102 ms at eight
([both in one session](#by-machine-and-model)).

Long form (TVSpeech, 23.7 s per utterance): 233 ms at one thread and **81 ms** at eight.

Without AMX — what an x86-64 CPU older than Sapphire Rapids or an AMD CPU gets — the engine runs
its f32 kernels: [Without AMX](#without-amx).

### Server

The server on the eight vCPUs, closed loop. Requests per minute:

| clients | 8 workers | 8 workers, `--batch 8` | 4 workers, `--batch 8` |
|---|---:|---:|---:|
| 8 | 7,361 | 7,374 | 7,182 |
| 16 | 7,520 | 7,512 | 8,734 |
| 32 | 7,531 | 8,794 | 9,894 |
| 64 | 7,524 | 9,430 | **10,148** |

Mean latency of a request in the same runs, in milliseconds (p99):

| clients | 8 workers | 8 workers, `--batch 8` | 4 workers, `--batch 8` |
|---|---:|---:|---:|
| 8 | 64 (134) | 64 (131) | 66 (99) |
| 16 | 126 (200) | 126 (206) | 109 (153) |
| 32 | 252 (327) | 214 (313) | 190 (260) |
| 64 | 499 (583) | 398 (543) | 369 (466) |

NeMo as eight single-threaded processes on the same machine: 1,042 requests per minute, with a
mean latency of 446 ms.

Open loop, mean latency in milliseconds (p99) at a fixed arrival rate — past its capacity a
server's queue grows for as long as the test runs, which shows as seconds:

| requests per minute | 6,000 | 7,000 | 8,000 | 9,000 | 10,000 |
|---|---|---|---|---|---|
| 8 workers | 64 (148) | 96 (240) | 549 (1,269) | 1,702 (3,251) | 3,063 (5,683) |
| 4 workers, `--batch 8` | 51 (134) | **64** (179) | **91** (202) | **104** (198) | **199** (373) |

So the capacity of this machine is about 7,500 requests per minute without batching and 10,100
with it, and one worker per physical core is the better layout once requests are batched (two
workers on the hyper-threads of one core share its L2). Every answer of these runs was compared per
utterance: no utterance ever got a second transcript, batched or not.

Why batching helps: the engine is bound by reading weights from memory, and a batch reads them once
for all its utterances. At one thread, batches of eight take 22.3 ms per utterance against 33.5 ms
one at a time (×1.5); beyond that the activations of the batch no longer fit in L2. Long clips
already spread each weight over hundreds of rows and gain nothing, which is why a batch is capped at
30 s of audio.

The loaded model takes about 0.9 GB of resident memory.

## Apple Silicon

MacBook Pro, M2 Pro (6 performance + 4 efficiency cores), built with no flags. There is no AMX on a
Mac: matrix products go through Accelerate and the rest is NEON, f32 end to end. The table is the
115M model in October 2026 on macOS 26.4; [the session of 2026-11-26](#by-machine-and-model), on
macOS 27.2 and with the 33M checkpoints, came out about a tenth faster.

| gs2_bench | |
|---|---|
| `verify` against the reference dumps (NeMo 2.4.0) | ALL MATCH |
| CER; transcripts identical to NeMo 2.4.0's | 5.47; 99.0 % |
| one request, 1 / 2 / 4 threads | 30.0 / 28.1 / 29.6 ms |
| long form (25 s clips), 1 / 2 / 4 threads | 161 / 141 / 120 ms |
| server, 4 workers, 4 clients | 4,895 requests per minute, mean latency 46 ms |

More threads help little because the products run on one matrix coprocessor per core cluster, so
the command line defaults to two.

## Without AMX

An x86-64 CPU without AMX — Intel before Sapphire Rapids, every AMD CPU — takes the f32 path: the
engine's own kernels over weights packed once, in AVX-512 or in AVX2 with FMA, whichever the CPU
has ([architecture.md](architecture.md#the-f32-kernels)). Nothing is rounded to fewer bits, and
the transcripts are those of the f32 path before (500 of 500 identical for both models below).

Measured on the c3-standard-8 of the other sections with AMX switched off (`TYPHOON_NO_AMX=1`), on
2026-12-27 and 28, with nothing else running: 500 held-out clips of GigaSpeech 2 Thai (2,502 s, 5.0 s a
clip), one clip after another, the best of three rounds. Seconds of sound per second of work;
PyTorch is NeMo 2.7.3 on PyTorch 2.15.0 for the two FastConformer models (greedy decoding, one
clip at a time) and the model's own code for PoopeyASR, fp32, with as many threads, all run on
this machine:

| model | threads | PyTorch | this engine, f32 | × | the f32 path before (`gemm` crate) |
|---|---:|---:|---:|---:|---:|
| `typhoon-asr-edge` | 1 | 35.1 | **95.4** | 2.7 | 49.3 |
| `typhoon-asr-edge` | 4 | 74.4 | **249.5** | 3.4 | 63.1 |
| `typhoon-asr-edge` | 8 | 70.3 | **248.6** | 3.5 | 48.7 |
| `typhoon-asr-realtime` | 1 | 17.8 | **37.9** | 2.1 | 17.9 |
| `typhoon-asr-realtime` | 4 | 46.5 | **109.8** | 2.4 | 39.4 |
| `typhoon-asr-realtime` | 8 | 40.5 | **109.1** | 2.7 | 33.7 |
| PoopeyASR 50M | 1 | 34.9 | **47.4** | 1.36 | 24.3 |
| PoopeyASR 50M | 4 | 108.0 | **140.5** | 1.30 | 54.6 |
| PoopeyASR 50M | 8 | 104.4 | **133.7** | 1.28 | 49.6 |

`typhoon-asr-edge` is decoded with patch decoding, its default; with greedy decoding, which is
what NeMo's number is, the engine does 103.9, 264.7 and 264.9. The machine has four physical cores
and eight hyper-threads: at "8" the engine was given eight threads here, and its default on this
path is four. (PyTorch and the last column were timed a day before the engine's column, on the
same machine in the same state.)

**AVX2 only.** The same machine with a build for AVX2 machines (`-C target-cpu=x86-64-v3`) that
is told to run without AVX-512 (`TYPHOON_F32_ISA=avx2`), against PyTorch held to AVX2
(`ONEDNN_MAX_CPU_ISA=AVX2`, `MKL_ENABLE_INSTRUCTIONS=AVX2`); a CPU that really has no AVX-512 has
other caches and clock speeds, so this shows the kernels, not such a machine:

| model | threads | PyTorch, AVX2 | this engine, AVX2 | × |
|---|---:|---:|---:|---:|
| `typhoon-asr-edge` | 1 | 31.2 | **62.8** | 2.0 |
| `typhoon-asr-edge` | 4 | 71.9 | **189.7** | 2.6 |
| `typhoon-asr-realtime` | 1 | 14.3 | **22.4** | 1.6 |
| `typhoon-asr-realtime` | 4 | 40.3 | **76.5** | 1.9 |
| PoopeyASR 50M | 1 | 24.7 | **30.0** | 1.21 |
| PoopeyASR 50M | 4 | 85.0 | **100.4** | 1.18 |

The FastConformer models are two to three and a half times as fast as NeMo on either
instruction set. PoopeyASR is ahead of PyTorch by a fifth to a third: that model is nearly all
matrix products, which PyTorch hands to a well-tuned library, so there is less overhead to win
back, and what is left in f32 is small — the layers that do four fifths of the work run within
3 % of what the kernel does with everything in the cache, and the rest waits for 200 MB of
weights to come from memory for every clip. With AMX the same machine does 236, 111 and 109 seconds of sound a second at one thread
for the three models; in 8 bits a CPU without AMX comes close to that ([below](#in-8-bits)).

## In 8 bits

`--precision int8` computes the linear layers in 8 bits
([architecture.md](architecture.md#the-int8-kernels)): on the VNNI instructions of a CPU without
AMX, and on the AMX int8 tiles where there are any. It is not the default, because the results
are no longer the model's to float precision; it is the fastest path on both kinds of CPU.

The machine and the 500 clips of the section above, on 2026-12-28, the best of three rounds;
seconds of sound per second of work at 1 / 4 / 8 threads:

| model | f32, no AMX | **int8, no AMX** | × | AMX bf16 (the default) | **int8, AMX** | × |
|---|---:|---:|---:|---:|---:|---:|
| `typhoon-asr-edge` | 95.4 / 249.5 / 248.6 | **226.8 / 485.2 / 477.6** | 2.4 / 1.9 / 1.9 | 236.0 / 497.8 / 499.1 | **270.0 / 515.0 / 510.1** | 1.14 / 1.03 / 1.02 |
| `typhoon-asr-realtime` | 37.9 / 109.8 / 109.1 | **102.3 / 262.6 / 258.6** | 2.7 / 2.4 / 2.4 | 110.9 / 275.7 / 273.1 | **140.8 / 309.6 / 306.1** | 1.27 / 1.12 / 1.12 |
| PoopeyASR 50M | 47.4 / 140.5 / 133.7 | **96.8 / 259.5 / 265.1** | 2.0 / 1.8 / 2.0 | 109.1 / 269.1 / 264.1 | **120.2 / 302.6 / 304.4** | 1.10 / 1.12 / 1.15 |

A CPU without AMX runs about as fast in 8 bits as a CPU with AMX does by default. Against
PyTorch on the same machine, at one thread: the 33M model in 8 bits without AMX is 6.5 times
NeMo, the 115M model 5.7 times, PoopeyASR 2.8 times (2.4 at four threads).

A build without AVX-512 (`-C target-cpu=x86-64-v3`, told to run as such) uses AVX-VNNI with
256-bit registers, which Intel CPUs have since Alder Lake; measured on the same machine, so this
shows the kernels and not such a CPU. At 1 / 4 threads: `typhoon-asr-edge` 62.8 / 189.7 in f32
and **146.5 / 354.4** in 8 bits, `typhoon-asr-realtime` 22.4 / 76.5 and **63.7 / 183.4**,
PoopeyASR 30.0 / 100.4 and **65.4 / 199.4**: 1.9 to 2.8 times the f32 kernels there as well.

**What it does to the transcripts.** 2,105 held-out clips of GigaSpeech 2 Thai (the 500 above are
among them), greedy decoding, the character error rate against the set's transcripts and the
transcripts that are the f32 path's:

| model | f32 | AMX bf16 | int8 |
|---|---:|---:|---:|
| `typhoon-asr-edge` | 12.12 % | 12.11 %, 97.1 % the same | 12.08 %, 85.8 % the same |
| `typhoon-asr-realtime` | 11.25 % | 11.24 %, 99.0 % the same | 11.26 %, 90.8 % the same |
| PoopeyASR 50M | 8.28 % | 8.28 %, 97.4 % the same | 8.30 %, 90.4 % the same |

The error rate does not move by more than a few hundredths of a point, which is what one run
differs from another by: the 8-bit path on a CPU without AVX-512 (AVX-VNNI) reads 12.11, 11.32
and 8.26 % on the same clips. What changes is that one clip in eight or so is written
differently where two readings are close; with patch decoding, the 33M model's default, 11.72 %
against 11.70 % in f32. On one machine the transcripts are the same whichever int8 kernel runs
(tiles against AVX-512 VNNI: 2,105 of 2,105, every model).

## Other platforms

x86-64 without AVX2 and Linux on ARM take the portable f32 path through the `gemm` crate. It gives
the same result and nobody has tuned it. One data point, Linux on ARM (a container on the same M2
Pro, four threads): `verify` ALL MATCH, transcripts identical to the macOS build's, 124 ms per
gs2_bench utterance — about four times the Accelerate number.

## With NeMo 2.4.0 and PyTorch 2.8.0

The comparison with NeMo in the Typhoon ASR Edge technical report
([arXiv:2611.39339](https://arxiv.org/abs/2611.39339)) was measured with NeMo 2.4.0 and PyTorch
2.8.0, and so were the NeMo numbers of this page until 2026-12-01. They are kept here, beside the
newer versions' where both were measured in one session. Same machine type (`c3-standard-8`), same
test sets, same scripts.

**One request at a time** — mean ms per utterance over the first 300 of gs2_bench, session of
2026-11-26. The eight-thread rows are the report's 56.7 ms and 102.2 ms.

| model | threads | NeMo 2.4.0 | this engine | × |
|---|---:|---:|---:|---:|
| `typhoon-asr-edge` | 1 | 113.1 | 16.7 | 6.8 |
| `typhoon-asr-edge` | 8 | 56.7 | 6.6 | 8.6 |
| `typhoon-asr-realtime` | 1 | 228.4 | 34.1 | 6.7 |
| `typhoon-asr-realtime` | 8 | 102.2 | 13.1 | 7.8 |

**Both versions in one session** — 2026-12-01, the same 300 utterances, the median of three
rounds. The two versions are within 6 % of each other at every setting.

| model | threads | NeMo 2.4.0 | NeMo 3.0.0 | this engine |
|---|---:|---:|---:|---:|
| `typhoon-asr-edge` | 1 | 112.9 | 113.1 | 15.5 |
| `typhoon-asr-edge` | 4 | 53.3 | 51.8 | 7.0 |
| `typhoon-asr-edge` | 8 | 58.4 | 56.2 | 6.8 |
| `typhoon-asr-realtime` | 1 | 234.1 | 230.0 | 35.0 |
| `typhoon-asr-realtime` | 4 | 96.5 | 91.4 | 13.7 |
| `typhoon-asr-realtime` | 8 | 102.9 | 101.8 | 13.4 |

As eight single-threaded processes NeMo 2.4.0 answered 1,926 requests per minute with the 33M
model (mean latency 241 ms) and 1,030 with the 115M (451 ms) in that session, and 1,016 with the
115M model in October 2026. Long form (TVSpeech, 23.7 s per utterance, October 2026): 410 ms per
utterance for NeMo 2.4.0 at eight threads, 81 ms for the engine.

**Accuracy** — CER in percent, and the share of transcripts that are NeMo 2.4.0's. With this
version the front end is the same on both sides ([Accuracy](#accuracy)), so what is left is bf16
rounding and NeMo's batching.

`typhoon-asr-edge`, greedy decoding, NeMo one utterance at a time (the report's 6.63 / 8.41, and
its 100 % identical transcripts on the FP32 path):

| | gs2_bench | TVSpeech |
|---|---|---|
| CER, NeMo 2.4.0 | 6.63 | 8.41 |
| CER, this engine: f32 path / AMX path | 6.63 / 6.61 | 8.41 / 8.40 |
| transcripts identical to NeMo 2.4.0's: f32 path / AMX path | 1,000 of 1,000 / 99.3 % | 570 of 570 / 92.8 % |

`typhoon-asr-realtime`, NeMo in batches of 16:

| set | NeMo 2.4.0 | this engine, AMX path | identical transcripts |
|---|---|---|---|
| gs2_bench | 5.47 | 5.49 | 98.5 % |
| TVSpeech | 8.35 | 8.34 | 91.6 % |
| thai-contextasr-bench | 10.34 | 10.36 | 95.0 % |

On the f32 path of a MacBook the engine's CER on gs2_bench is 5.47 and 99.0 % of the transcripts
are NeMo 2.4.0's.

## Choosing threads and workers

- **Command line**: `--threads 0` (the default) uses every core on Linux and two threads on macOS.
- **Server, lowest latency**: `--workers` = number of vCPUs. A request is decoded by one thread, so
  its latency is the one-thread number above while a worker is free.
- **Server, most requests per minute**: `--workers` = number of physical cores and `--batch 8`.
  Nothing changes below saturation; above it the throughput ceiling rises by about a third.
- `TYPHOON_PIN=1` pins worker *i* to CPU *i*, which helps when the scheduler moves workers between
  cores of a busy machine.

## Reproducing

The by-machine tables, on any machine with the exported models under `models/` and the test sets
under `data/`:

```bash
python baseline/prepare_data.py --sets tvspeech contextasr
# the audio of gs2_bench is a dataset of its own on the Hub
python baseline/prepare_data.py --sets gs2_bench --gs2-audio OWNER/gs2_bench

# every model, one request at a time: thread counts, the threads of the long sets, streams at once
baseline/bench_table.sh out/this-machine "1 2 4 8" 8 16
# the server: "<workers>:<batch>:<clients>,..." (needs a Python with aiohttp)
baseline/bench_table_server.sh out/this-machine "8:1:8,16,64 4:8:64"
python baseline/bench_table.py "this machine=out/this-machine"      # the tables, in markdown
```

`bench_table.sh` needs the binary and a shell, nothing else, so it also runs inside the server's
container image (`BIN=/usr/local/bin/typhoon-asr MODELS=/models DATA=…`).

The detailed tables, step by step:

```bash
BIN=engine/target/release/typhoon-asr
M=models/typhoon-asr-edge            # or models/typhoon-asr-realtime
NEMO=typhoon_asr_edge.nemo           # or typhoon-asr-realtime.nemo

# accuracy and latency of the engine: per-utterance hypotheses and timings in one JSON
# (--patch off is greedy decoding, which is what NeMo's numbers are; without it a hybrid
#  checkpoint is decoded with patch decoding, its default)
$BIN --threads 8 --patch off bench --model $M --manifest data/gs2_bench/manifest.jsonl \
    --out engine_gs2.json
python engine/tools/score.py engine_gs2.json

# the NeMo baseline (an environment with nemo_toolkit[asr]): CER, single-request latency, 8 processes
python baseline/bench_nemo.py --mode cer --nemo $NEMO \
    --manifest data/gs2_bench/manifest.jsonl --threads 4 --batch-size 16 --out nemo_cer_gs2.json
python baseline/bench_nemo.py --mode latency --nemo $NEMO \
    --manifest data/gs2_bench/manifest.jsonl --threads 8 --limit 300 --skip-api --out nemo_latency.json
python baseline/bench_nemo.py --mode mp --nemo $NEMO \
    --manifest data/gs2_bench/manifest.jsonl --workers 8 --threads 1 --limit 800 --out nemo_mp.json
python engine/tools/score.py engine_gs2.json --nemo nemo_cer_gs2.json    # both CERs, identical transcripts

# the server under load (loadtest.py needs aiohttp)
engine/target/release/typhoon-asr-server --model $M --workers 8 --port 8090 &
python engine/tools/loadtest.py --url http://127.0.0.1:8090/v1/transcribe \
    --manifest data/gs2_bench/manifest.jsonl --concurrency 8 --requests 1000 --out load_c8.json
python engine/tools/loadtest.py --url http://127.0.0.1:8090/v1/transcribe \
    --manifest data/gs2_bench/manifest.jsonl --concurrency 64 --rate 8000 --requests 1500 --out load_r8000.json

# batches against one utterance at a time: time per utterance, and that the output is bit-identical
$BIN --threads 1 batch --model $M --manifest data/gs2_bench/manifest.jsonl --sizes 4,8
```

Cloud VMs drift by 10–20 % within minutes. Compare two builds in the same session, alternating
runs, and discard the first run after a VM starts.
