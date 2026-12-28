# PoopeyASR checkpoints

Beside the Typhoon ASR FastConformer family the engine runs
[Paxa PoopeyASR](https://huggingface.co/paxalabs/paxa-poopeyasr-50m) by Paxa Labs
([arXiv:2612.05198](https://arxiv.org/abs/2612.05198)): 50.5M parameters, Thai and English, a time
span for every syllable, whole clips or a live stream.

It is another architecture, so it is another module of the library (`typhoon_asr::poopey`),
written from the model's reference code and checked against it. The two families share the linear
kernels (AMX bf16, f32, Accelerate), the thread pool and the programs; nothing of the
FastConformer path was changed for it.

| | |
|---|---|
| whole clips, with syllable times | `transcribe`, `bench`, `POST /v1/transcribe`, `POST /v1/audio/transcriptions` |
| recordings longer than 30 s | cut at pauses and read piece by piece, as the model's package does |
| the model's own stream (640 ms chunks) | `stream`, `transcribe --as-stream`, `GET /v1/stream` |
| the model's word boost | `--keywords` / `keywords`, `--boost-score` / `boost_score` |
| checking against the reference | `verify` with a reference directory ([below](#checked-against-the-reference)) |

Not for these checkpoints: `batch`, `spot`, patch and beam decoding and the keyword pipelines of
the hybrid checkpoints, which are built on a transducer and sub-word pieces.

## Get the model

There is no export step: the engine reads the model repository as it is downloaded, and needs two
files of it. The repository is gated (a free sign-up on its page).

```bash
hf auth login
hf download paxalabs/paxa-poopeyasr-50m config.json model.safetensors \
    --local-dir models/paxa-poopeyasr-50m
```

`model.safetensors` holds the weights in fp32. On a CPU with AMX the engine packs the linear
layers to bf16 in memory when it loads them, as it does for the other models; the repository's
`model.bf16.safetensors` and `model.int8.safetensors` are not read.

## Command line

```bash
typhoon-asr transcribe --model models/paxa-poopeyasr-50m clip.wav
# {"audio_s":4.99,"decoder":"poopey-ctc","file":"clip.wav",
#  "text":"that is all quite true mister never been said sir ferden ando brown",
#  "syllables":[{"start":0.0,"end":0.78,"text":"that "},{"start":0.78,"end":0.92,"text":"is "}, ...],
#  "frames":250,"n_syllables":17,"places":128,"feat_ms":...,"enc_ms":...,"dec_ms":...,"total_ms":...}

# boost words: comma-separated, or @file with one a line
typhoon-asr transcribe --model models/paxa-poopeyasr-50m --keywords 'ferdinando, neverbend' clip.wav
# "text":"that is all quite true mister never been said sir ferdinando brown"

# the file as a live stream reads it
typhoon-asr transcribe --model models/paxa-poopeyasr-50m --as-stream clip.wav

# a manifest: latency and real-time factor one clip at a time, or every clip as a stream
typhoon-asr bench  --model models/paxa-poopeyasr-50m --manifest data/gs2_bench/manifest.jsonl
typhoon-asr stream --model models/paxa-poopeyasr-50m --manifest data/gs2_bench/manifest.jsonl
typhoon-asr --threads 1 stream --model models/paxa-poopeyasr-50m --manifest ... --concurrency 8
```

A syllable's span runs from the end of the one before it, so a pause shows as a span far longer
than a spoken syllable; the model writes English in lower case, numbers as words and no
punctuation.

## The server

A PoopeyASR directory is loaded like any other model (`--model NAME=DIR`, or found under
`--models-dir`) and can be the default. It answers the same endpoints under its name
([api.md](api.md) has the endpoints themselves); what differs is said here.

```bash
typhoon-asr-server --models-dir models --workers 8
curl -s --data-binary @clip.wav 'localhost:8080/v1/transcribe?model=paxa-poopeyasr-50m'
```

```json
{
  "text": "that is all quite true mister never been said sir ferden ando brown",
  "model": "paxa-poopeyasr-50m",
  "audio_seconds": 4.99,
  "n_tokens": 67,
  "timing_ms": {"queue": 0.0, "decode_wav": 0.1, "features": 1.0, "encoder": 44.6,
                "decoder": 10.6, "keywords": 0.0, "total": 56.5},
  "syllables": [{"start": 0.0, "end": 0.78, "text": "that "}, {"start": 0.78, "end": 0.92, "text": "is "}, ...],
  "timestamps": {"word": [{"text": "that", "start": 0.43, "end": 0.78}, {"text": "is", "start": 0.78, "end": 0.92}, ...]}
}
```

With `keywords=ferdinando, B2B` the text reads "… said sir ferdinando brown" and the answer adds

```json
"keywords": [{"text": "ferdinando", "start_s": 3.38, "end_s": 4.14, "score": 20.0}],
"keywords_left_out": ["B2B"]
```

- `syllables` are the model's own, always sent. `timestamps.word` are runs of them for subtitles:
  a new run at a space (English words), at a pause, or once the run is two seconds long; a run
  after a pause starts with the speech, not with the pause. Thai words are not looked up in a
  word list, so a Thai run is a stretch of syllables, not a dictionary word. `n_tokens` counts
  the characters of the text.
- The OpenAI-shaped endpoint answers in its usual shape, with `timestamps.word` and
  `timestamps.syllable`.
- A recording may be as long as the server allows (`--max-audio`); it is cut into pieces of at
  most 30 s first (below), so its cost grows with its length and no faster.
- **`keywords`** are the words of the model's word boost, and `boost_score` (0 to 20, default 2)
  is what each character of a boost word is worth, in natural log probability. `tau` and spoken
  forms (`Linux = ลินุกซ์`) belong to the keyword boosting of the hybrid checkpoints and are not
  read: an entry's written text is the boost word. The answer's `keywords` lists the boost words
  that stand in the text, each with `start_s`, `end_s` and, as `score`, the bonus it carried in
  the search (`boost_score` times its characters); whether the boost put a word there or the
  model had written it anyway is not told apart. `keywords_left_out` names the words the model
  cannot write, for example one with a digit. On the OpenAI-shaped endpoint `prompt` is
  read as a list of boost words when `keywords` is absent.

### Streaming

`ws://host/v1/stream?model=paxa-poopeyasr-50m` speaks the protocol of [api.md](api.md): the same
messages in, the same events out, the same limits (idle time, backlog, message size, shutdown).

```json
{"type": "ready", "model": "paxa-poopeyasr-50m", "streaming": "poopey"}
{"type": "partial", "segment": 0, "text": "that is our", "stable": false, "settled": 0, "start_s": 0.0, "end_s": 1.4, "decode_ms": 16.5, "step": 2}
{"type": "partial", "segment": 0, "text": "that is all quite true mis", "stable": false, "settled": 8, "start_s": 0.0, "end_s": 2.0, "decode_ms": 18.0, "step": 3}
{"type": "partial", "segment": 0, "text": "that is all quite true mister never been", "stable": false, "settled": 23, "start_s": 0.0, "end_s": 2.6, "decode_ms": 21.5, "step": 4}
{"type": "final", "segment": 0, "text": "that is all quite true mister never been said sir ferdinando brown", "start_s": 0.0, "end_s": 4.99,
 "syllables": [{"start": 0.0, "end": 0.78, "text": "that"}, ...], "keywords": [{"text": "ferdinando", "start_s": 3.38, "end_s": 4.14, "score": 20.0}],
 "n_tokens": 66, "steps": 8, "decode_ms": 27.0, "compute_ms": 165.3}
{"type": "done", "segments": 1, "audio_s": 4.99}
```

(A session with `keywords=ferdinando`; "that is our" is the first reading of the newest syllables,
which the next chunk corrects.)

Each session has a thread that runs the model's own stream. A `partial` comes after every chunk
of 640 ms that changed the text: first the syllables that are final, then the newest syllables on
their first reading, which the next chunk may still correct. `settled` is the number of leading
characters that will not change. The server's pause detection closes a segment as for the other
models (700 ms of silence, or 15 s); the `final` is the segment's text with its syllables, and the
next segment starts a new stream. With `keywords` the final lists the boost words found, and
`settled` stops where the boost search may still replace what was heard.

## How the audio is read

**Whole clips.** 16 kHz mono in, a 128-bin log-mel spectrogram, two convolutions to 50 frames a
second, eight Transformer blocks over the frames, a classifier that says at which frames a
syllable ends, one vector per syllable pooled from its frames, ten larger blocks over the
syllables, and a small decoder that writes each syllable's characters at 6 to 12 places with CTC.
Every block attends over the whole clip.

**Recordings of any length** (`PoopeyModel::recognize`, the programs' default). The model was
trained and tested on clips of at most 30 s. A longer recording is cut at the quietest tenth of a
second between 15 s and 30 s into each piece, and the pieces' texts are joined with a space. The
last syllable of a piece would run to the end of the sound and is ended 0.1 s after its speech
instead; a vowel written before its consonant (เ แ โ ใ ไ) is moved from the end of one syllable
to the next, where it is spoken. These three steps are those of the model's Python package
(`poopeyasr.load(...).transcribe(...)`). `PoopeyModel::transcribe` is the model alone: one clip,
whole, as `infer.py` of the model repository reads it.

**The stream** (`PoopeyStream`). Chunks of 640 ms. Each chunk goes through the frame blocks
twice: when it arrives, and again with the chunk after it, over the stored block inputs of the
twelve chunks before. Syllables are cut on the states of that moment, the syllables heard in a
chunk are read together with those after them and the eight before them, and they are final one
chunk later: measured over 200 clips fed in packets of 100 ms, it took the median syllable 1.04 s
after its end to become final, and nine in ten took at most 1.3 s. A chunk is read once 50 ms of sound past it
have arrived. The stream and the whole-clip reading are two readings by
design (the stream sees one chunk ahead and uses the classifier's second output), so their texts
differ on some clips; the model's code does the same.

The engine's stream drops the samples, feature rows and states it has passed, so a stream of an
hour holds what a stream of a minute does. A pause keeps its frames until the next syllable ends;
the server starts a new stream when nothing has been written for 20 s.

**Word boost** (`WordBoost`). Without boost words each place writes its likeliest character. With
them, a beam search (8 paths) over the places picks the characters that score best on the log
probability plus `score` for every character of a boost word found in the text, so a boost word
wins where the model heard something close to it, and elsewhere the text is the model's own. In a
stream a boost word can replace what was heard once the stream has heard the word whole.
Punctuation in a boost word reads as a space ("Wi-Fi" as "wi fi").

## Checked against the reference

`verify` holds the engine to the model's own `infer.py`, run in fp32 with PyTorch. It reads a
reference directory written from that code:

- `manifest.jsonl`, one line per clip: `name`, `audio_filepath` and `text` (what `infer.py`
  writes for the whole clip), and, each of them optional, `stream_text` and `stream_syllables`
  (the model's stream over the clip), `boost_words`, `boost_text` and `boost_stream_text` (with
  the package's word boost), `recognize_text`, `recognize_syllables` and
  `recognize_stream_syllables` (the clip as the package's recognizer reads it: cut at pauses,
  tidied). A syllable is `{"start": s, "end": s, "text": "..."}`.
- `<name>.safetensors`, optional, with the activations after each stage of the whole-clip
  reading as float32 arrays: `mel`, `front`, `pos`, `f0` … `f7`, `fnorm`, `cut`, `ends`,
  `pooled`, `z0`, `zpos`, `b0` … `b9`, `bnorm`, `places`, `p0`, `c0`, `c1`, `logits`, `tokens`,
  `slots`. Without the file the texts are the check, which is how a set of hundreds of clips is
  compared.

```bash
TYPHOON_NO_AMX=1 typhoon-asr verify --model models/paxa-poopeyasr-50m --ref engine_ref/poopey
# == en-neverbend (79840 samples, 250 frames, 17 syllables)
#   mel        499x128   max|d| 1.049e-5  rel 6.940e-6
#   front      250x384   max|d| 6.884e-6  rel 7.395e-7
#   ...
#   f7         250x384   max|d| 1.984e-4  rel 6.881e-7
#   cut        250x2     max|d| 5.341e-4  rel 1.230e-6
#   ends        17x1     max|d| 0.000e0  rel 0.000e0
#   ...
#   logits     128x101   max|d| 2.804e-4  rel 8.550e-6
#   tokens     128x1     max|d| 0.000e0  rel 0.000e0
#   text MATCH
#   stream text MATCH
#   stream syllable times MATCH
#   stream in other pieces MATCH
#   boost text MATCH
#   boost stream text MATCH
#   recognizer text MATCH
#   recognizer syllables MATCH
#   recognizer stream syllables MATCH
# ...
# 8 of 8 texts equal to the reference; largest relative difference of an activation 3.23e-5; backend f32
# VERIFY OK
```

Per clip: every stage of the whole-clip reading (features, front end, each block, the cut, the
pooling, the logits) with its largest difference, the syllable ends, the characters and the text;
the stream's text and syllable times, and that the stream gives the same result when the sound
arrives in pieces of another size; where the manifest has them, the recognizer's text and
syllables for the recording and the texts with the boost words. On the f32 path everything has to agree, the
activations to float precision. With AMX the linear layers round to bf16: the stages are reported,
and a text may differ at a near-tie.

What was measured (the model as downloaded on 2026-12-09; 500 held-out clips of GigaSpeech 2
Thai, 2,502 s; reference: `infer.py` and the package in fp32 with PyTorch):

| | f32 path (AVX-512 or AVX2 kernels) | AMX bf16 path |
|---|---|---|
| largest relative difference of an activation | 3.5e-5 | (rounding to 16 bits) |
| whole-clip text equal to the reference | 500 of 500 | 488 of 500 |
| stream text equal | 500 of 500 | 488 of 500 |
| stream syllable times equal | 500 of 500 | 475 of 500 |
| recognizer text equal | 500 of 500 | 488 of 500 |

On both paths the stream gave the same text and times whether the sound arrived in pieces of
100 ms or of 61 ms, on every clip. The clips where the bf16 path differs do so by a character
or two: the character error rate against the set's transcripts is 6.82 % for the reference and
for the f32 path, and 6.81 % (three errors fewer of 1,775) on the bf16 path. Syllable times differ more often than texts because a boundary that moves by
one frame moves a time by 20 ms. Keeping the boundary classifier in f32 was tried and gave no
more equal texts for a quarter less speed, so every linear layer takes the bf16 kernel.

## Speed

One GCP `c3-standard-8` (Intel Xeon Platinum 8481C, Sapphire Rapids, 4 physical cores / 8 vCPUs,
AMX), nothing else running, on 2026-12-28. The 500 clips of the checks above (2,502 s, 5.0 s a
clip), one clip after another, the model loaded and the sound in memory before the clock starts;
the best of three rounds. PyTorch is the model's code (`infer.py`, fp32 weights, fp32 arithmetic)
run on the same machine with PyTorch 2.15.0 and as many threads, a day earlier.

Whole clips, seconds of sound per second of work (mean time a clip in brackets):

| threads | PyTorch | AMX bf16 (the default with AMX) | f32 (the default without) | int8, no AMX | int8, AMX tiles |
|---:|---:|---:|---:|---:|---:|
| 1 | 34.9 (143 ms) | **109.1** (44 ms) | 47.4 (104 ms) | **96.8** (50 ms) | **120.2** (40 ms) |
| 4 | 108.0 (46 ms) | **269.1** (17 ms) | 140.5 (34 ms) | **259.5** (18 ms) | **302.6** (15 ms) |
| 8 | 104.4 (48 ms) | **264.1** (17 ms) | 133.7 (36 ms) | **265.1** (17 ms) | **304.4** (15 ms) |

Against PyTorch that is 1.3 times as fast in f32, 2.4 to 2.8 times in 8 bits without AMX, 2.5 to
3.1 times on AMX bf16 and 2.8 to 3.4 times on the int8 tiles.

The int8 columns are `--precision int8`, the linear layers in 8 bits
([performance.md](performance.md#in-8-bits)). In 8 bits the texts are no longer the reference's
on every clip: of 2,105 held-out clips 90 % are written as the f32 path writes them, and the
character error rate is 8.30 % against 8.28 %.

The model's stream, the sound fed in pieces of 100 ms as fast as the engine takes them; the work
as a share of the sound's length (in brackets: mean / 99th percentile of the time a chunk takes):

| threads | PyTorch | AMX bf16 | f32 | int8, no AMX | int8, AMX tiles |
|---:|---:|---:|---:|---:|---:|
| 1 | 11.6 % | **2.6 %** (16 / 28 ms) | 6.5 % | **2.7 %** (16 / 31 ms) | **2.1 %** (13 / 24 ms) |
| 4 | 3.9 % | **1.3 %** (8 / 14 ms) | 2.3 % | **1.2 %** (7 / 14 ms) | **1.1 %** (7 / 12 ms) |

Eight streams at once, each on one thread (`--threads 1 stream --concurrency 8`), took 154 s of
sound per second on the eight vCPUs with AMX bf16 (measured a day earlier): the machine holds
that many live streams when it does nothing else, a chunk then taking 30 ms on average (99th
percentile 58 ms).

A CPU without AMX takes the f32 path by default and does in 8 bits what the AMX path does. A
build for CPUs without AVX-512 does 30.0 and 100.4 seconds of sound a second at one and four
threads in f32 (PyTorch held to AVX2: 24.7 and 85.0), 65.4 and 199.4 in 8 bits
([performance.md](performance.md#without-amx)). On the f32 path the default is one thread a
physical core (four here).

## As a library

```rust
use std::path::Path;
use typhoon_asr::{poopey::PoopeyModel, read_wav_16k};

let model = PoopeyModel::load(Path::new("models/paxa-poopeyasr-50m"))?;
let samples = read_wav_16k(Path::new("clip.wav"))?;

// a recording of any length; boost words are optional
let boost = model.word_boost(&["ferdinando", "Wi-Fi"], typhoon_asr::poopey::boost::SCORE);
let out = model.recognize(&samples, Some(&boost))?;
println!("{}", out.text);
for s in &out.syllables {
    println!("{:.2}-{:.2} {}", s.start, s.end, s.text);
}

// a live stream: feed samples as they come
let mut stream = model.stream().with_pending(true);
for piece in samples.chunks(1600) {
    if stream.feed(piece) > 0 {
        let newest: String = stream.pending().iter().map(|s| s.text.as_str()).collect();
        println!("{} | {}", stream.text(), newest);
    }
}
stream.finish();
println!("{}", stream.result_tidied().text);
```

## Licence and credit

The code of this repository is under the Apache License 2.0. The module `typhoon_asr::poopey` is
a Rust port of the reference inference code of Paxa PoopeyASR (`infer.py` of the model repository
and the `poopeyasr` package, Copyright 2026 Paxa Labs, Apache License 2.0); see [NOTICE](../NOTICE).

The model weights are not part of this repository and are not downloaded by it. They are
published by Paxa Labs under Creative Commons Attribution-ShareAlike 4.0 on a gated repository.
If you use the model, credit "Paxa PoopeyASR by Paxa Labs" with a link to
[its model page](https://huggingface.co/paxalabs/paxa-poopeyasr-50m); if you share it or a model
made from it, the same credit, a statement of your changes and CC BY-SA 4.0 apply. The engine
changes nothing on disk: it reads `model.safetensors` and rounds the linear layers to bf16 in
memory on machines with AMX.
