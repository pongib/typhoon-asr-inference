# How the engine is checked

A reimplementation of a neural network can be subtly wrong and still produce plausible text. The
engine is therefore held to NeMo at three levels — tensors, transcripts, error rates — and every
change to it is held to the previous build.

## 1. Tensor by tensor against NeMo

`engine/tools/dump_reference.py` runs a few utterances through NeMo and writes what NeMo computed
at every stage; `typhoon-asr verify` runs the same audio through the engine and compares.

```bash
# an environment with NeMo, e.g.  pip install "nemo_toolkit[asr]==2.4.0" torch==2.8.0 soundfile
python engine/tools/dump_reference.py --nemo typhoon_asr_edge.nemo \
    --manifest data/gs2_bench/manifest.jsonl --n 4 --out engine_ref/typhoon-asr-edge

engine/target/release/typhoon-asr verify --model models/typhoon-asr-edge --ref engine_ref/typhoon-asr-edge
```

```
== 108-108913-46 (37764 samples)
  frames: got 237 want 237
  feats        max|d| 5.668e-5  mean|d| 7.137e-7  rel 8.551e-7  (n=18960)
  enc frames: got 30 want 30
  pre_encode   max|d| 1.526e-5  mean|d| 2.136e-6  rel 1.603e-6  (n=7680)
  xscaled      max|d| 2.441e-4  mean|d| 3.418e-5  rel 1.603e-6  (n=7680)
  pos_emb      max|d| 9.537e-7  mean|d| 4.472e-9  rel 7.807e-9  (n=15104)
  layer0       max|d| 1.256e-5  mean|d| 2.025e-6  rel 1.445e-6  (n=7680)
  encoder      max|d| 6.676e-6  mean|d| 4.873e-7  rel 6.091e-7  (n=7680)
  tdt tokens MATCH (got 9 want 9), timestamps MATCH
  tdt text   MATCH
  ctc_logprobs max|d| 3.624e-5  mean|d| 6.121e-6  rel 3.124e-7  (n=61470)
  ctc tokens MATCH (got 9 want 9)
...
ALL MATCH (f32 (Accelerate, 152 linears))
```

Per utterance: the log-mel features, the output of the subsampling, the scaled input and the
positional encoding, the first conformer layer, the encoder output and — for a hybrid checkpoint —
the CTC log-probabilities, each with its largest and mean absolute difference; then the decoded
token ids and the frames they were emitted on, which have to be NeMo's exactly. The dumps are
plain little-endian f32 files with a `meta.json`, so they can be made once on a machine with NeMo
and copied anywhere.

The last line names the path that ran. On an AMX machine run it twice — as it is (bf16) and with
`TYPHOON_NO_AMX=1` (f32) — since the two paths share little code below the layer level. On the
bf16 path the tensor differences are larger (rounding to 16 bits) and the tokens of the
verification clips are still NeMo's.

**Which NeMo.** The dumps have to come from NeMo 2.4, as in the command above. NeMo 2.5 changed
its log-mel front end at the two ends of an utterance — the signal is padded with zeros instead of
its reflection, and the last frame no longer counts — and the engine computes the features the
earlier way. With dumps of NeMo 3.0.0, `verify` therefore reports the features as different and
`MISMATCHES FOUND`: about 1 % relative, nearly all of it in the first frame and in the last one,
which the newer front end sets to zero (the frames between them differ by less than 0.1 in units
of the normalised features). Everything after the front end is the same computation: of twelve
clips checked that way, four per checkpoint, the decoded tokens were NeMo's on eleven. What the
difference does over whole test sets is in the next section.

**PoopeyASR.** The other model family is held to its own reference in the same way: the
reference is what the model's `infer.py` computes, and `verify` compares every stage, the text,
the stream and, with the model's package, the boost words and the reading of long recordings
([poopeyasr.md](poopeyasr.md#checked-against-the-reference)).

## 2. Transcripts and error rates over whole test sets

`bench` writes every hypothesis; `baseline/bench_nemo.py --mode cer` does the same for NeMo, and
`engine/tools/score.py` scores both with one piece of code and counts identical transcripts
([performance.md](performance.md#reproducing) has the commands). For `typhoon-asr-edge`, decoded
greedily as NeMo does:

| set | CER, NeMo | CER, engine (AMX bf16) | identical transcripts |
|---|---|---|---|
| gs2_bench (1,000) | 6.57 | 6.61 | 89.8 % |
| TVSpeech (570) | 8.37 | 8.40 | 64.6 % |
| thai-contextasr-bench (2,062) | 9.59 | 9.62 | 84.1 % |

For `typhoon-asr-realtime`:

| set | CER, NeMo | CER, engine (AMX bf16) | identical transcripts |
|---|---|---|---|
| gs2_bench (1,000) | 5.54 | 5.49 | 96.9 % |
| TVSpeech (570) | 8.27 | 8.34 | 83.2 % |
| thai-contextasr-bench (2,062) | 10.37 | 10.36 | 91.1 % |

NeMo here is NeMo 3.0.0 with PyTorch 2.15.0. A transcript that differs is, apart from the front
end's two ends, a greedy decision between two tokens whose scores are almost equal; which way it
falls changes with bf16 rounding, and in NeMo itself with the batch size, the numeric precision
and the version: NeMo 3.0.0 and NeMo 2.4.0 agree on 89.2 % of the gs2_bench transcripts with the
33M model and on 96.8 % with the 115M. That is
why the gate is the error rate (within 0.1 of NeMo's) together with `verify`, and not 100 %
identical strings.

## 3. Against the previous build

Optimisations must not change the output at all. The rule for every change to a kernel or to the
decoder:

- `verify` stays `ALL MATCH` on both paths;
- the transcripts of the test sets are identical, string for string, to the previous build's
  (`bench --out` before and after, then compare the `hyp` fields);
- a new vector or tile code path has a unit test that it produces the bits of the scalar code it
  replaces, and an environment switch that turns the old path back on for A/B timing
  ([architecture.md](architecture.md#environment-switches)).

`typhoon-asr batch` applies the same idea to batching: it transcribes a manifest in batches
and one utterance at a time and compares tokens, frames and the encoder output bit for bit.
For keyword boosting, `spot --check` runs every (utterance, list) pair through the code path the
server uses and counts differing lines, and `kws_api_check.py --ref` does it through HTTP.

## 4. Proofs and model checking

Some parts of the engine have properties that tests can only sample, so they are also checked
formally ([../formal/README.md](../formal/README.md) has the statements and what each model
leaves out):

- **Lean 4** (`formal/lean`, no dependencies beyond core Lean), theorems for every input:
  - the card recipe's spotter skips a keyword when an upper bound on its best alignment is below
    the threshold. Two of the three bounds are proved to be upper bounds, so pruning never drops a
    spot the full search would keep; and the overlap rule is proved to keep pairwise disjoint spots
    and to drop a candidate only for a kept spot of at least its score;
  - the verified pipeline's spotter: the bound in front of it never gives up a surface that would
    have passed the gate, whatever limits a verifier file sets; a spot's numbers belong to one
    path; and the search without a waiting limit is exactly the Python original's search with its
    limit, on any vocabulary that holds each of its characters as a piece (a unit test checks the
    public vocabularies) — together with one small input on which a limit that counts the frames
    really waited does lose a name with a pause in it. The model of this spotter is also run: a
    unit test compares the code with the model's answers on 2,000 generated inputs;
  - what is written once the verifier has scored the candidates: only candidates at or above
    their threshold, never two on the same frame, in time order, and a candidate is only displaced
    by one that is at least as probable.
- **TLA+** (`formal/tla`, checked with TLC), every interleaving of a small configuration: the
  spin-waiting thread pool (every task of every parallel region runs exactly once, no lost
  wake-up, every call returns), the leader/follower batched decoder (no request answered twice,
  none stranded), and the two kinds of streaming session (events reach the client in segment
  order, nothing of a segment after its final, `done` last and with the right count, the queue to
  the engine within its bound, and every session ends and its thread returns whatever the client
  does — also one that stops sending without a word — and whenever the server is asked to stop).
  Each specification has deliberately broken variants that TLC must reject, to show the model can
  see the bug it guards against.

```bash
cd formal/lean && lake build                                   # Lean 4 via elan; the toolchain is pinned
TLA2TOOLS=/path/to/tla2tools.jar formal/tla/run.sh             # TLC, any Java 11+
```

CI runs both on every push.

## 5. Unit tests and CI

`cargo test --release` in `engine/` runs the unit tests: bit-exactness of the vector paths against
their references, the tokenizer against SentencePiece's own encodings, the keyword parser and
spotter, the decoders, the VAD of the streaming endpoint. With exported weights under `models/`
it also runs the streaming endpoint end to end (`tests/stream_sessions.rs`): a server process and
WebSocket clients that send far faster than the engine decodes, go silent, send too much at once
or leave, for both kinds of checkpoint. Tests that need AMX skip themselves on a CPU without it, and CI runs on
hosted runners without AMX — so before a change to `amx.rs` is merged, the tests and `verify` have
to be run on a Sapphire Rapids (or later) machine by hand.
