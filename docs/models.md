# Models

The engine runs NeMo FastConformer checkpoints of the Typhoon ASR family. It does not read `.nemo`
files directly: a one-off export turns a checkpoint into a directory of plain files, and everything
else — the command line, the server, the tools — takes that directory.

## Public checkpoints

| checkpoint | size | head | notes |
|---|---|---|---|
| [`typhoon-ai/typhoon-asr-edge`](https://huggingface.co/typhoon-ai/typhoon-asr-edge) | 33M | TDT + CTC | Thai; keyword boosting and patch decoding |
| [`typhoon-ai/typhoon-asr-edge-streaming`](https://huggingface.co/typhoon-ai/typhoon-asr-edge-streaming) | 33M | TDT + CTC | the streaming variant: one checkpoint with 0.96 s or 0.48 s of look-ahead, or full context |
| [`typhoon-ai/typhoon-asr-realtime`](https://huggingface.co/typhoon-ai/typhoon-asr-realtime) | 115M | RNN-T | Thai |
| [`typhoon-ai/typhoon-isan-asr-realtime`](https://huggingface.co/typhoon-ai/typhoon-isan-asr-realtime) | 115M | RNN-T | fine-tuned for the Isan dialect |
| [`paxalabs/paxa-poopeyasr-50m`](https://huggingface.co/paxalabs/paxa-poopeyasr-50m) | 50.5M | CTC | Thai and English, a time span for every syllable; Paxa Labs' model, of another architecture, read as it is downloaded: [poopeyasr.md](poopeyasr.md) |

The two edge checkpoints are 16 conformer layers × 256 with 4 attention heads, 8× depthwise-striding
subsampling, an 80-bin log-mel front end, a 2048-piece SentencePiece BPE vocabulary (identity
normaliser), and two heads on one encoder: a TDT transducer (640-wide LSTM prediction network,
durations 0–4) and CTC. Both pass `verify` against NeMo 2.4.0 on the AMX path and on the f32 path,
the streaming one in each of its three attention contexts, and on the f32 path every transcript of
gs2_bench and TVSpeech is NeMo's character for character (NeMo 2.4.0 in fp32, one utterance at a
time: 3,140 of 3,140 utterance-heads for `typhoon-asr-edge`, 4,710 of 4,710 over the three contexts
of the streaming checkpoint). Their `config.json`, `vocab.json` and `tokenizer.json` are tracked
under `models/` (they are what the export writes, so exporting leaves the working tree clean),
and so are the keyword verifiers fitted for them ([keyword-boosting.md](keyword-boosting.md)); the
weights are not.

The two 115M checkpoints are 17 conformer layers × 512 with 8 attention heads, the same subsampling
and front end, a 2048-piece BPE vocabulary of their own (`nmt_nfkc` normaliser) and one head, an
RNN-T transducer with a 640-wide LSTM prediction network. Both pass `verify` against NeMo 2.4.0 on
the AMX path and on the f32 path, and their `config.json`, `vocab.json` and `tokenizer.json` are
tracked the same way.

The last row is the one model of another architecture that is supported beside the family: Paxa
PoopeyASR (50.5M parameters, Thai and English, syllable times) is eight Transformer blocks × 384
over the frames, a classifier that says where a syllable ends, ten blocks × 512 over the
syllables and a small decoder that writes each syllable's characters with CTC. It passes `verify`
against the model's own reference code: on the f32 path every text of 500 clips is the
reference's. Its repository is read as it is downloaded and has a page of its own,
[poopeyasr.md](poopeyasr.md); the rest of this page is about the FastConformer checkpoints.

## Exporting a checkpoint

```bash
curl -L -O https://huggingface.co/typhoon-ai/typhoon-asr-edge/resolve/main/typhoon_asr_edge.nemo
pip install torch numpy safetensors sentencepiece pyyaml       # no NeMo needed for this step
python engine/tools/export_weights.py typhoon_asr_edge.nemo models/typhoon-asr-edge
# wrote 651 tensors, 33.2M params, 2048 pieces (bpe, normaliser identity), model_type=tdt
#   durations=[0, 1, 2, 3, 4] ctc=yes -> models/typhoon-asr-edge
```

The directory name is the model's name in the server (`--models-dir models`). The export takes a
few seconds for a 33M checkpoint and about ten for a 115M one (Python 3.11 or newer) and writes:

| file | content |
|---|---|
| `model.safetensors` | every tensor of the checkpoint as f32 (BatchNorm statistics included; the engine folds them into the convolutions when it loads) |
| `config.json` | the hyper-parameters the engine needs: front end, encoder, prediction and joint networks, decoding (`rnnt` or `tdt` with its durations), the CTC head if there is one |
| `vocab.json` | id → SentencePiece piece |
| `tokenizer.json` | the pieces with their scores, the tokenizer's normaliser and its surface for `<unk>`: the engine's own text → ids encoder, used by keyword boosting |

A 33M model directory is 133 MB on disk and about 0.4 GB resident once loaded. A 115M one is
462 MB on disk and about 0.9 GB resident, and loading it takes around a second.

The other checkpoints export the same way, each from the `.nemo` file of its Hugging Face
repository into a directory named after it (`models/typhoon-isan-asr-realtime` for the Isan
checkpoint). The streaming one streams with fixed log-mel statistics (below); its tracked
`config.json` carries them, and an export into a directory that already has them keeps them:

```bash
python engine/tools/export_weights.py typhoon_asr_edge_streaming.nemo models/typhoon-asr-edge-streaming
# kept the global log-mel statistics of the existing models/typhoon-asr-edge-streaming/config.json (...)
python engine/tools/export_weights.py typhoon-asr-realtime.nemo models/typhoon-asr-realtime
# wrote 688 tensors, 115.4M params, 2048 pieces (bpe, normaliser nmt_nfkc), model_type=rnnt durations=[]
#   ctc=no -> models/typhoon-asr-realtime
```

## What the engine supports

Everything is sized from `config.json`, so there is no model-specific code path:

- **Encoder**: NeMo `ConformerEncoder` with `rel_pos` self-attention, `dw_striding` subsampling by
  8, batch-norm in the convolution module, full context or chunked-limited context with causal
  convolutions (cache-aware streaming checkpoints).
- **Transducer head**: a one-layer LSTM prediction network and a joint network, as plain RNN-T or
  as TDT (token-and-duration transducer; greedy decoding follows NeMo's `greedy_batch` label
  looping).
- **CTC head** of hybrid checkpoints (NeMo `EncDecHybridRNNTCTCBPEModel`): greedy CTC decoding
  with `--head ctc`, and the frame-level log-probabilities that keyword boosting and patch
  decoding use.
- **Tokenizer**: SentencePiece BPE; `nmt_nfkc` and `identity` normalisers.
- **Front end**: NeMo's `AudioToMelSpectrogramPreprocessor` in evaluation mode, with `per_feature`
  normalisation or fixed global statistics.

Not supported: other encoders (Conformer with striding subsampling, Squeezeformer, …), layer-norm
convolution modules, multi-layer prediction networks, word-piece or character vocabularies, and
LM fusion. The export and the loader reject what they recognise as unsupported, but they do not
recognise everything: `verify` (below) is how to know that a new checkpoint is right.

### Hybrid TDT + CTC checkpoints

A hybrid checkpoint exports with the same command; `/v1/models` then reports
`"decoder": "tdt"`, both heads and `"keyword_boosting": true`. For such a model:

- the default transducer decode is **patch decoding** — the greedy path plus local alternatives
  wherever the runner-up token or duration is a close call, each alternative judged by both heads
  ([architecture.md](architecture.md#decoding)). `--patch off` gives plain greedy, `--beam 6` an
  adaptive beam rescored with the CTC head;
- requests may carry a keyword list ([keyword-boosting.md](keyword-boosting.md));
- `--loop-guard` falls back to the CTC decode when the transducer decode loops on an utterance.

### Cache-aware streaming checkpoints

A hybrid checkpoint trained with chunked-limited attention and causal convolutions (NeMo's
cache-aware streaming recipe) is the same network to the engine: offline it runs in one pass with
the chunk mask, and as a stream it runs chunk by chunk with per-layer caches, so text that has been
emitted never changes. A stream cannot use `per_feature` normalisation (it needs the whole
utterance), so export such a checkpoint with fixed per-bin log-mel statistics:

```bash
python engine/tools/export_weights.py my-streaming.nemo models/my-streaming --global-stats stats.pt
#   stats.pt: a torch file with `mean[80]` and `std[80]` of the unnormalised log-mel
engine/target/release/typhoon-asr --norm global bench --model models/my-streaming \
    --manifest data/gs2_bench/manifest.jsonl
engine/target/release/typhoon-asr --threads 1 stream --model models/my-streaming \
    --manifest data/gs2_bench/manifest.jsonl --limit 300
```

`stream` simulates a live stream packet by packet and reports, per utterance, the text against the
one-shot decode, when each token became final, the lag behind the audio and the compute per chunk;
`--mode redecode` does the same for an offline checkpoint (what the server's WebSocket does for
one), and `--concurrency N` runs N streams at once to find how many real-time streams a machine
holds. The server's WebSocket picks the cache-aware path by itself for such a checkpoint.

#### Several look-aheads in one checkpoint

`typhoon-asr-edge-streaming` was trained with three attention contexts, so one set of weights
serves three trade-offs between delay and accuracy. A context is `L,R` in encoder frames of 80 ms:
how far back a frame sees, and how far ahead. A stream advances by one chunk of `R + 1` frames.

| `--att-context` | look-ahead | chunk | CER as a stream: gs2_bench / TVSpeech | CER offline, default decode |
|---|---|---|---|---|
| `130,12` (the default) | 0.96 s | 1.04 s | 7.51 / 10.05 | 7.15 / 9.54 |
| `70,6` | 0.48 s | 0.56 s | 8.37 / 11.43 | 7.94 / 10.82 |
| `-1,-1` | the whole utterance | not a stream | – | 6.24 / 8.28 |

(CER as in [performance.md](performance.md). "As a stream" is greedy decoding with the fixed
statistics, which is what a stream emits; "offline" is one pass with the chunk mask, per-utterance
normalisation and patch decoding.) The option is global — `typhoon-asr --att-context 70,6 stream …`,
`typhoon-asr-server --att-context 70,6`, or the environment variable `TYPHOON_ATT_CONTEXT=70,6`
— and applies to the checkpoints that were trained with that context: a checkpoint with a single
context is not affected, a multi-context checkpoint without it refuses to load. To change the
default itself, export with `export_weights.py … --att-context L,R`; `dump_reference.py` and
`bench_nemo.py` take the same option, so that NeMo is run in the context being checked.

## Checking a checkpoint of your own

1. Export it and run `typhoon-asr transcribe` on a few files.
2. In an environment with NeMo, dump the reference activations, then compare:

   ```bash
   python engine/tools/dump_reference.py --nemo my-model.nemo \
       --manifest data/gs2_bench/manifest.jsonl --n 4 --out engine_ref/my-model
   engine/target/release/typhoon-asr verify --model models/my-model --ref engine_ref/my-model
   ```

   `verify` prints the largest difference at every stage (mel features, subsampling, positional
   encoding, first layer, encoder output and, for a hybrid, the CTC log-probabilities), whether the
   decoded tokens and their timestamps are NeMo's, and ends with `ALL MATCH` or
   `MISMATCHES FOUND`. Run it once more with `TYPHOON_NO_AMX=1` on an AMX machine to check the f32 path as
   well.
3. Compare CER over a test set: `typhoon-asr bench --out engine.json`, NeMo with
   `baseline/bench_nemo.py --mode cer`, and `engine/tools/score.py engine.json --nemo nemo.json`
   for the two side by side with the share of identical transcripts.

More on the method: [verification.md](verification.md).

## Licences

The checkpoints belong to their authors and are distributed under the terms on their model cards.
The small JSON files tracked under `models/` are derived from those checkpoints and are covered by
the same terms; see [models/README.md](../models/README.md). PoopeyASR's weights are Paxa Labs'
(CC BY-SA 4.0, a gated repository); nothing of them is tracked here.
