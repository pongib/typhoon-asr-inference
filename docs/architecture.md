# How the engine works

The engine is a from-scratch implementation of NeMo's FastConformer inference path. Nothing of
NeMo or PyTorch is linked; the only numeric dependencies are the `gemm` crate (the portable f32
fallback), `realfft` for the STFT and, on macOS, Accelerate.

## The pipeline

```
16 kHz samples
  -> log-mel features     features.rs      pre-emphasis, STFT (512 / 400 / 160), 80 mel bins, per-feature normalisation
  -> 8x subsampling       subsampling.rs   three stride-2 convolutions (depthwise-separable), a linear to d_model
  -> N conformer layers   encoder.rs       feed-forward, self-attention (relative positions), depthwise convolution,
                                           feed-forward
  -> transducer decode    decoder.rs       LSTM prediction network + joint network, RNN-T or TDT; or greedy CTC
  -> text                 tokenizer.rs     SentencePiece pieces -> string
```

`model.rs` assembles these from a model directory and is the public surface of the library:
`Model::load`, `transcribe`, `transcribe_batch`, `transcribe_boosted`, plus `StreamSession` for
cache-aware checkpoints. One encoder frame is 80 ms of audio.

## Three numeric paths, one result

| path | where | how |
|---|---|---|
| AMX bf16 | Intel Sapphire Rapids and later, Linux | linear layers on AMX tiles: weights and inputs rounded to bf16, sums accumulated in f32 |
| f32, packed kernels | x86-64 without AMX: AVX-512, or AVX2 with FMA | linear layers on the engine's own f32 kernels over weights packed once (`f32k.rs`), vector math in the same width |
| f32, Accelerate | Apple Silicon | `cblas_sgemm` for the products, NEON for the rest |
| f32, portable | everything else (Linux on ARM, x86-64 before AVX2) | the `gemm` crate |

The path is chosen once at start-up from what the CPU reports (`TYPHOON_NO_AMX=1` forces f32,
`TYPHOON_F32_ISA=avx2` makes the engine run as on a CPU without AVX-512).
The f32 paths compute what NeMo computes. The AMX path differs only by the bf16 rounding of the
weights and inputs of its linear layers, in the encoder and in the decoder — the attention
products, normalisation and activations stay f32 — and its transcripts differ from NeMo's on a
few percent of utterances, always at a near-tie.

A fourth path is taken only on request, `--precision int8`: the linear layers in 8 bits, on the
VNNI instructions or on the AMX int8 tiles ([below](#the-int8-kernels)). It is the fastest on
every x86-64 CPU that has one of the two, and its transcripts differ from the f32 path's on one
utterance in eight or so, without a change of the error rate that 2,105 clips can show.

## The AMX kernel

One `TDPBF16PS` instruction multiplies a 16×32 block by a 32×16 block into 16×16 f32 sums. The
kernel (`amx.rs`) keeps a 2×2 block of accumulator tiles — 32×32 of the output — live over the
whole inner dimension, and reads the weight from tiles packed once at load time in exactly the
order the loop consumes them.

What bounds this kernel is memory, not the multiplier. With its weight in L1 a k-step (four tile
loads, four multiplies) takes 27.5 ns, which asks for 73 GB/s of weights; one Sapphire Rapids core
delivers 155 GB/s from L2, 33 GB/s from L3 and 13.5 GB/s from DRAM. One utterance through the 115M
model streams about 200 MB of encoder weights, most of it from DRAM. So the rest of this section is
about touching each weight once and wasting nothing around the kernel.

- **Cache-line alignment.** A tile is 16 rows of 64 bytes. Loaded from a buffer that starts on a
  64-byte boundary every row is one cache line and `TILELOADD` takes 2.8 ns; from a buffer that
  does not — glibc's `malloc` returns large blocks 16 bytes past a boundary — every row straddles
  two lines and the load takes 18.3 ns. `aligned.rs` therefore provides `AVec` for the kernel's own
  buffers and `AlignedAlloc`, a global allocator that aligns every allocation of 1 KB or more. A
  program that embeds the library should install it as the two binaries do:

  ```rust
  #[global_allocator]
  static GLOBAL: typhoon_asr::aligned::AlignedAlloc = typhoon_asr::aligned::AlignedAlloc;
  ```

- **The epilogue in AVX-512.** After each 32×32 block come the bias, the activation and the copy
  or residual add. Written as two 512-bit vectors per row this is as fast as the tile arithmetic
  it follows; left to the compiler it took as long as the block itself.
- **A feed-forward module without its hidden matrix.** The first linear of a feed-forward block
  used to write a [T, 4d] f32 matrix that the second read back and converted to bf16. A finished
  32×32 block of the first is exactly one region of the second's input tiles, so the epilogue
  rounds to bf16 and writes there directly.
- **One task per column block** when a product has as many column blocks as threads: the row
  blocks of a column block read the same weight tiles, which then come from memory once and stay on
  one core.
- **Prefetch two k-steps ahead into L1.** The tiles of a column block are contiguous over k, which
  the hardware prefetcher follows; a short software prefetch covers its ramp-up.

Tried and dropped because they were slower or neutral: one interleaved weight stream, prefetching
tens of kilobytes ahead into L2, pacing the prefetch through the compute-only phases, transparent
huge pages, prefetching the input tiles. Not adopted because they change the output: int8 weights
and activations (ten times the numerical error of bf16), bf16 attention.

## The f32 kernels

A CPU without AMX multiplies in f32 (`f32k.rs`), and the layout follows from one fact: a layer's
weight is a constant that is multiplied thousands of times. It is packed once, when the model is
loaded, into panels of 16 outputs, `[N / 16][K][16]`, so that the kernel reads it as one stream of
64 bytes a step. A general-purpose GEMM has to rearrange both operands on every call (and this
weight reaches it transposed); with the `gemm` crate that was most of a layer's time.

The micro-kernel holds a block of rows of x against a panel in registers: per input it loads the
panel's 16 weights once and adds them, scaled by x, to every row's accumulator, the scalar
broadcast from memory inside the FMA. AVX-512 takes 24 rows at a time (24 accumulators, the two
FMA units of a core busy for twelve cycles a step); AVX2 takes six rows against the two halves of
a panel. A product of few rows — the decoder multiplies one vector at a time — takes up to eight
panels at once instead, so that there are still eight independent sums. K is cut in chunks of
about 256 inputs and N in groups of 32 panels: the weights of a group (512 KB) stay in the
second-level cache while the rows of x go by.

Three things were measured rather than assumed:

- **Where the rows lie.** In the caller's matrix the rows of a block lie K floats apart, and K is
  known only when the model is loaded. Twenty-four addresses that differ by a run-time amount
  are more than a compiler can keep in sixteen registers: it derived each from the one before by
  an addition, and that chain of 24 additions a step set the pace, not the FMA units — 13
  multiply-adds a cycle on a core that can do 32. A block's rows are therefore first copied, a
  chunk of K at a time, to a buffer in which they lie a fixed distance apart; every address is
  then one moving pointer plus a constant, and the same core does 27 a cycle. The distance is an
  odd number of cache lines, so the rows also cannot push each other out of the first-level
  cache (rows 512, 1024 or 2048 floats apart, the wide side of every feed-forward pair, fall
  into one or two of its 64 sets). The copy is at most 24 KB and costs what half a panel does,
  for the up to 32 panels the block is used for.
- **Weights that are not in the cache.** A model's weights are far larger than the caches (200 MB
  in f32 for PoopeyASR), so every time a layer comes round its weights have to come from memory
  again. The first block of rows of a product therefore asks, at every step, for the weights it
  will read one panel later, and the blocks after it find the group in the second-level cache.
  For a product of few rows, which is one block, that is the whole product: the layers that read
  a syllable or a character at a time went from 32 and 48 to 44 and 62 billion multiply-adds a
  second on one core. Products of fewer than eight rows are left alone: the one that matters, a
  decoder multiplying one vector at a time, has its weights in the cache, and asking ahead made
  its decoding a fifth slower.
- **Hyper-threads.** Two threads of one core share its FMA units, and the second one only adds
  waiting. On the f32 path the default thread count is therefore one a physical core (the AMX
  path keeps every hyper-thread, as measured for it).

The attention products (`sgemm.rs`) run on the same kernels, their left operand through the same
copy (neither operand is a weight, so nothing is packed beforehand; PoopeyASR's blocks lay the
keys and the values of each head out as panels once a call, because where they lie a step of
the kernel is a jump of a page), and the vector math (`fastmath.rs`) has the same two widths:
AVX2 computes, eight lanes at a time, what an AVX-512 lane computes. The f32
transcripts did not move: 500 of 500 identical to the `gemm` path for `typhoon-asr-edge` and for
`typhoon-asr-realtime`, at one, four and eight threads. What it gives against PyTorch is in
[performance.md](performance.md#without-amx).

## The int8 kernels

`--precision int8` (`TYPHOON_PRECISION=int8`) puts the linear layers in 8 bits (`i8k.rs`): every
projection of the subsampling, of the encoder blocks, of the decoder and of the CTC head; for
PoopeyASR every linear layer. The weights are quantised once, when the model is loaded, with one
scale per output. Every row of an input is quantised when a product is called, by itself: its
range, widened to hold zero, is laid over the 256 steps of a byte (a scale and an offset per
row). The sums are 32-bit integers, hence exact, and a result is the sum times the two scales
plus the bias. Everything else — attention products, convolutions, normalisation, activations —
stays f32.

Because a row is quantised by itself, its result does not depend on the rows it is multiplied
with: a stream and a whole clip, or one thread and eight, give the same numbers, as on the
other paths.

Two kinds of kernel compute the same integer sums:

- **VNNI** (`vpdpbusd`, AVX-512 VNNI or AVX-VNNI). One instruction does 64 multiply-adds where an
  f32 FMA does 16, and two start a cycle: with everything in the cache a Sapphire Rapids core does
  337 billion multiply-adds a second in 8 bits against 66 in f32 (190 with the 256-bit registers
  of AVX-VNNI). The instruction multiplies unsigned bytes by signed ones, so the packed weight
  holds the quantised value plus 128, and the kernel takes 128 times the sum of the row's bytes
  off again at the end. The layout is the f32 kernels': panels of 16 outputs (64 bytes for four
  inputs), the rows of a block copied a fixed distance apart, the first block of a product
  asking for the weights a panel ahead.
- **The AMX int8 tiles** (`tdpbssd`), on a CPU that has them, for products of eight rows or more:
  32 rows against 32 outputs over 64 inputs a step, the rows read where they lie (a tile load
  takes its 16 rows at any distance).

The last step — the row's offset times the sum of the output's weights, the two scales, the
bias, the activation — is one piece of code for both, and a test holds each kernel to the plain
definition, value for value: on one machine the tiles and the VNNI kernels wrote the same
transcript for every one of 2,105 clips with each of three models. Between a CPU with AVX-512
and one without, the f32 code around the linear layers (layer norm, softmax) differs in the last
bit, as it does on the f32 path; in 8 bits such a difference can move a value to the next step,
and 5 to 10 % of the transcripts differ between the two, at the same error rate.

What was measured rather than assumed:

- **The rule for a row.** With one scale and no offset (the row's largest magnitude on step 127),
  a row that is never negative — everything after a ReLU — uses half its steps. With scale and
  offset, 1.5 to 4 % more transcripts are the f32 path's, and the error rate of the 115M model,
  which the symmetric rule had moved from 11.25 to 11.35 %, is 11.26 %; it costs 2 % of the speed.
- **The activation belongs in the kernel's last step.** Applied afterwards it ran on one thread,
  and at four threads it was most of a feed-forward stage: in the last step, on the thread that
  computed the results, the 33M model went from 438 to 472 seconds of sound a second.
- **A product of few rows is as fast as its weight can be read**, so it is split across threads by
  the size of the weight, not by the count of multiply-adds; the decoder's products were never
  split before, on the f32 path either (the 33M model at four threads in f32: 213 to 264).
- **bf16 is no gain without AMX.** `vdpbf16ps`, the bf16 instruction of AVX-512, does 43 billion
  multiply-adds a second on that core, fewer than an f32 FMA, and bf16 weights widened for an FMA
  60: a CPU without AMX has an f32 path and an int8 path, and no bf16 path.

What it does to the transcripts and to the speed is in
[performance.md](performance.md#in-8-bits).

## Around the kernel

- **Elementwise math** (`fastmath.rs`): `exp` by range reduction and a degree-6 polynomial
  (relative error 2e-7), 16 lanes wide on AVX-512; LayerNorm over interleaved rows; softmax with a
  vector maximum. Each vector path is tested to produce the bits of its scalar reference.
- **Attention** (`sgemm.rs`): the products with K = 64 or K = T are too small and too oddly shaped
  for tiles and stay f32, on a register-blocked AVX-512 micro-kernel. The relative-position
  projection of a given length is computed once and cached.
- **Subsampling**: activations are kept channels-last so depthwise taps are contiguous and the
  pointwise convolutions are plain products; the three stages are fused band by band so a band's
  activations stay in cache.
- **The allocator**: activation buffers of every layer are freed and allocated at the same sizes
  again and again; with glibc's default thresholds each of them is an `mmap` and a page-fault
  storm (8 % of a transcription). `tune_allocator()` raises the thresholds once at start.

## The thread pool

One transcription is about 200 parallel regions of tens of microseconds each. A pool that parks
its workers pays a kernel wake-up per region: with rayon, scheduling was 40 % of all cycles at
eight threads and eight threads were only 1.4× faster than one. `pool.rs` is a small fork-join
pool whose workers spin on an epoch counter while the engine is busy (a region costs 1–2 µs of
synchronisation) and park after about a millisecond without work, so an idle process burns
nothing. Regions never nest, and the pool serves one calling thread at a time: when two threads
transcribe at once, the second runs its regions on its own thread. The pool's protocol is
model-checked with TLA+ ([../formal/README.md](../formal/README.md)).

The server does not use it for requests: there a request is one worker thread and the engine runs
single-threaded inside it, which gives the best throughput per core. AMX tile state is per thread,
so workers never contend.

## Decoding

**Greedy transducer decoding** follows NeMo's label-looping algorithm for both RNN-T and TDT (for
TDT the joint also predicts how many frames to skip). Three things make it cheap without changing
its result:

- The joint's output layer is the expensive part and it is memory-bound, so while the prediction
  network's state is unchanged the joint is evaluated for a block of frames at once; blanks are
  consumed inside the block and a token restarts the block at the new frame. The decode then costs
  one small product per emitted token rather than one per frame.
- The LSTM's input projection depends only on the token just emitted, so it is precomputed for the
  whole vocabulary; a step is one recurrent product.
- Every utterance starts from the same prediction state, computed once per model.

**Batches.** `Model::transcribe_batch` stacks the frames of several utterances into one matrix.
Every linear layer of the encoder is then one product over all of them and reads its weight once;
attention and the depthwise convolutions run per utterance, so nothing is padded and clips of any
length mix; the decoder steps all utterances together. A row of a matrix product does not depend
on the other rows, so each utterance's encoder output is bit-identical to running it alone —
`typhoon-asr batch` checks exactly that on a manifest.

**Beyond greedy, for hybrid checkpoints.** A hybrid checkpoint has two opinions about every
utterance: the transducer's and the CTC head's.

- *Adaptive beam* (`--beam 6`): branch only where the runner-up token or duration is within a
  margin, rescore the survivors with the CTC head. It buys a few tenths of a point of CER and
  costs about a quarter more latency, because every alternative is carried to the end of the
  utterance.
- *Patch decoding* (`patch.rs`, the default for hybrid checkpoints): most of what a beam changes
  is one or two tokens. So the greedy path is kept as it is, and at a close call an alternative
  walks on its own only until it lands on a frame the greedy path visited with the same last token
  — it has rejoined, usually within a handful of steps. The stretch in between is a candidate
  *patch*, judged by the transducer's log-probability difference over the stretch plus the CTC
  head's log-likelihood difference; patches above a threshold are written in, best first, never
  overlapping. An utterance without a close call decodes greedily, bit for bit. This recovers
  the beam's accuracy for a few percent of latency.

## Streaming

A full-context checkpoint cannot emit text before it has heard the whole utterance, so the
WebSocket endpoint segments the audio at pauses with an energy VAD and decodes the open segment
again from its start every 480 ms; partial text may change until the segment closes.

A cache-aware streaming checkpoint is trained with chunked-limited attention and causal
convolutions, and `StreamSession` (`stream.rs`) runs it the way it was trained: the encoder takes
one chunk of frames at a time with per-layer caches of the attention keys and values and of the
convolution history, and the greedy transducer is carried across chunks. The frames it produces
are those of the one-pass offline forward with the chunk mask, so a stream's text equals the
offline greedy text, and a token that has been emitted never changes. Compute per chunk is constant
instead of growing with the segment.

Either way a session is a small protocol between the socket, the VAD and the decoder — a thread of
its own for a cache-aware checkpoint, jobs in the shared worker pool otherwise. A session cannot
be held open or filled up by its client: one that goes silent is ended after the idle time, and
one that sends faster than the engine decodes is made to wait, because the server stops reading
its socket once the session holds its backlog of undecoded audio. Both protocols are model-checked
with TLA+ ([../formal/README.md](../formal/README.md)): events reach the client in segment order,
`done` comes last with the right count, the queue to the engine stays within its bound, and every
session ends whatever its client does.

## Apple Silicon

Accelerate's `cblas_sgemm` runs on the matrix coprocessor of the M-series chips and is an order of
magnitude faster than a NEON kernel on one core. Two details matter (`accel.rs`): Accelerate is up
to 3.5× slower when it has to transpose a PyTorch-layout weight on every call, so weights are kept
pre-transposed; and it reads memory it has not touched recently at about 9 GB/s while `memcpy`
streams at 51 GB/s, so a large encoder weight is first copied into a per-thread scratch buffer and
multiplied from there.

## Environment switches

For measuring and debugging; none is needed in normal use.

| variable | effect |
|---|---|
| `TYPHOON_PROFILE=1` | accumulate wall time per operation and print it |
| `TYPHOON_PRECISION=f32` / `int8` | what the programs' `--precision` sets: f32 everywhere, or the linear layers in 8 bits |
| `TYPHOON_NO_AMX=1` | take the f32 path on an AMX machine |
| `TYPHOON_F32_ISA=avx2` / `off` | run as a CPU without AVX-512 (and without AMX) would; `off`: no packed f32 kernels, the `gemm` crate as before |
| `TYPHOON_NO_ACCELERATE=1` | macOS: the portable `gemm` path instead of Accelerate |
| `TYPHOON_STAGE_KB` | macOS: weight size from which a product is multiplied from a staged copy (default 256, 0 = never) |
| `TYPHOON_AMX_PFD` | weight prefetch distance in k-steps (default 2) |
| `TYPHOON_MV_PF` | rows the decoder's matrix-vector product prefetches ahead (default 8) |
| `TYPHOON_NO_POS_CACHE=1` | recompute the positional projection for every utterance |
| `TYPHOON_SOFTMAX_REF=1`, `TYPHOON_LN_REF=1`, `TYPHOON_EPI_REF=1`, `TYPHOON_FF_REF=1`, `TYPHOON_FEWCOL=pair` | the reference implementation of one optimisation each (same output; for A/B timing) |
| `TYPHOON_PIN=1` | server: pin worker *i* to CPU *i* |
| `TYPHOON_BATCH_GREEDY=1` | server: a free worker takes every waiting request instead of its share (same throughput at saturation, worse tail latency) |
| `TYPHOON_KWS_NOPRUNE=1`, `TYPHOON_KWS_DEBUG=1` | keyword spotting without pruning; pruning statistics |
| `TYPHOON_DEC_I8=1`, `TYPHOON_ATT_AMX=1` | experimental int8 decoder weights and bf16 attention: they change the output and are off |

Two variables are settings of a deployment rather than switches: `TYPHOON_ATT_CONTEXT` (the
look-ahead of a multi-context streaming checkpoint, [models.md](models.md)) and `TYPHOON_KWS_THETA`
(the keyword verifier's thresholds, [keyword-boosting.md](keyword-boosting.md)).

## Code map

```
engine/crates/typhoon-asr/src         the library (`typhoon_asr`)
  model.rs        load a model directory, transcribe / transcribe_batch / transcribe_boosted
  features.rs     log-mel front end, incremental MelStream
  subsampling.rs  8x depthwise-striding subsampling (offline and causal)
  encoder.rs      conformer layers, relative-position attention, offline and chunk-by-chunk forward
  decoder.rs      prediction + joint networks, greedy RNN-T / TDT, batched decode, adaptive beam, CTC head
  patch.rs        patch decoding
  stream.rs       StreamSession for cache-aware checkpoints
  amx.rs          AMX bf16 kernels, weight packing, runtime detection
  f32k.rs         packed f32 kernels for the linear layers without AMX (AVX-512, AVX2)
  i8k.rs          int8 kernels for the linear layers (VNNI, AMX tiles); precision.rs: which arithmetic was asked for
  sgemm.rs  fastmath.rs  tensor.rs    small f32 products, vector math, matrix primitives
  accel.rs        Accelerate bindings (macOS)
  aligned.rs      cache-line aligned buffers and the global allocator
  pool.rs         the spinning fork-join pool
  tokenizer.rs  spm.rs                ids -> text, text -> ids (SentencePiece BPE)
  kws.rs          keyword boosting: tau-splice on the CTC head, pruning bounds
  kwspot.rs  pipeline.rs  verify.rs  score.rs  xsim.rs  transplant.rs  translit.rs  translit_nn.rs
                  the verified keyword pipeline
  weights.rs  profile.rs              safetensors loading, the opt-in profiler
  poopey/         the other model family, PoopeyASR (docs/poopeyasr.md): mel.rs (128-bin log-mel),
                  net.rs (convolutions, Transformer blocks, syllable pooling, character decoder),
                  stream.rs (the 640 ms stream), boost.rs (word boost), recording.rs (long recordings)
engine/crates/typhoon-asr/src/bin     the two programs of the package (features `cli`, `server`)
  typhoon-asr.rs                       the command line
  typhoon-asr-server/             HTTP / WebSocket server (main.rs, stream.rs, poopey.rs, index.html)
```
