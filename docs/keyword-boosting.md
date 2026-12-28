# Keyword boosting

A speech model spells a name it has rarely seen the way it sounds. Keyword boosting lets a request
say which names to expect — products, people, places — and get them written correctly, without
retraining anything.

It works on the **CTC head of a hybrid TDT + CTC checkpoint** — `typhoon-asr-edge` and
`typhoon-asr-edge-streaming` among the public ones: that head gives a probability for
every token on every 80 ms frame, which is what a keyword can be aligned against. An RNN-T
checkpoint has no such head; `GET /v1/models` says `"keyword_boosting": true` for a model that can
boost, and a request with a list for a model that cannot is answered with a 400.

A PoopeyASR model takes `keywords` too, as the words of its own word boost: another mechanism
(a beam search over the model's character places), described in [poopeyasr.md](poopeyasr.md).
Everything below is about the hybrid FastConformer checkpoints.

## Sending a list

`keywords` goes with the request, as a query parameter or a form field, on `/v1/transcribe`,
`/v1/audio/transcriptions` and (as a query parameter, for the whole session) on `/v1/stream`:

```bash
# entries separated by commas or newlines
curl -s --data-binary @clip.wav 'localhost:8080/v1/transcribe?model=typhoon-asr-edge&keywords=ฉะเชิงเทรา,Typhoon'
# or a JSON array
curl -s -F file=@clip.wav -F model=typhoon-asr-edge -F 'keywords=["ฉะเชิงเทรา","Typhoon"]' localhost:8080/v1/transcribe
```

The answer is the transcript with the accepted keywords written in, plus what was found:

```json
{
  "text": "…",
  "keywords": [{"text": "ฉะเชิงเทรา", "start_s": 1.04, "end_s": 1.68, "score": 0.998}],
  "timing_ms": {"keywords": 4.2, "…": "…"}
}
```

`keywords` is present whenever the request carried a list (empty when nothing was spotted).
`score` is the verifier's probability (0 to 1) when the verified pipeline runs with a verifier, and
otherwise the alignment's own score: the mean log-probability per piece, 0 being certain.

### Entries said one way and written another

A name written in Latin script is usually pronounced in Thai, and then the acoustic model hears
Thai. An entry can carry the forms it is *said* in; those are what is aligned, and the entry's text
is what is written:

```
Linux = ลินุกซ์ | ลีนุกซ์
Silicon Valley = ซิลิคอนวัลเลย์
```

In a JSON array the same entry is an object, which may also set a threshold of its own:

```json
[{"text": "Linux", "spoken": ["ลินุกซ์", "ลีนุกซ์"], "tau": -5}, "Typhoon"]
```

A hit then says which form matched: `{"text": "Linux", "spoken": "ลินุกซ์", …}` (under the verified
pipeline that can also be an alias the engine made itself). The spoken forms that work are the
spellings the model itself writes: transcribe a clip without the list and copy what comes out. In
the text form `=` and `|` are reserved.

### Limits and the threshold

- At most 2,000 forms (texts plus spoken forms) of up to 200 characters each per request.
- `tau` (query parameter or form field, default −4): the minimum mean log-probability per piece of
  an accepted spot. Lower finds more and risks more false hits.
- On `/v1/audio/transcriptions` the OpenAI `prompt` field is read as a list when `keywords` is
  absent, split on commas, newlines and spaces.
- A list in a query string is fine for a handful of entries; send a long one as a form field.
- Compiled lists are cached by their text, so sending the same list with every request costs
  nothing to parse.

### What makes a good list

- **Names, not vocabulary.** Product names, people, places, organisations. Common words and
  numbers in a list fire where they were not said and make the transcript worse.
- **Short entries shadow long ones.** Overlapping spots are resolved by score, so `Silicon` next
  to `Silicon Valley` can take the span of the longer entry. Prefer the full name.
- A list of the names a deployment cares about, sent with every request, is the intended use:
  entries that are not spoken cost almost nothing and rarely fire.

## Two pipelines

`--kws-pipeline` of the server chooses (`verified` is the default; the command line's `spot`
subcommand has the same switch as `--pipeline`).

### `card`: the tau-splice

The basic recipe, named after the model card it comes from.

1. Every keyword becomes a small lattice of all its SentencePiece segmentations.
2. The lattice is Viterbi-aligned against the CTC log-probabilities: each piece is emitted on one
   frame (and may stretch over following ones), consecutive pieces may be up to 6 blank frames
   apart, and the alignment may start and end anywhere in the utterance.
3. Spots that reach `tau` are kept; overlapping spots are resolved greedily by score.
4. Each kept spot replaces the tokens the transcript had inside its frame span with the keyword's
   text. The CTC and transducer heads share the encoder's frames, so the splice goes into the
   transducer's transcript.

Long lists stay cheap because most keywords are never aligned: three upper bounds on the score any
alignment could reach are tried first, cheapest first, and a keyword whose bound is below `tau` is
skipped. The spots found are exactly those of the full search — two of the bounds and the overlap
rule are proved in Lean ([../formal/README.md](../formal/README.md)). A 500-entry list costs 2–3 ms
on a 10 s utterance.

### `verified`: aliases, a tolerant spotter and a verifier

The splice above trusts one number. The verified pipeline spends a few milliseconds more to look
at each candidate properly before writing it:

1. **Surfaces.** An entry is searched under its own spelling, its spoken forms and, for Latin
   script, Thai aliases: letter-by-letter rules (`LVMH` → `แอลวีเอ็มเอช`) and, when it is installed, a
   small character Transformer that transliterates Latin names into the Thai spellings an acoustic
   model tends to produce.
2. **A tolerant spotter.** Case-insensitive, scoring per character relative to the best token of
   each frame. It may skip characters at a penalty, so a misheard letter does not lose the whole
   name, and it may wait between two pieces for as long as the frames in between are silent, so
   neither does a pause between a first and a last name or between the digits of a number.
3. **Loose gates** drop the hopeless candidates.
4. **The verifier.** Every survivor is spliced into the transcript on its own and judged by
   gradient-boosted trees on: the spotter's numbers, how much the CTC head prefers the edited
   sentence, how much the transducer head prefers it in a window around the edit, and how similar
   the replaced text is to the keyword across scripts (a correct `LVMH` often replaces
   `แอลวีเอ็มเอช`, which a likelihood test alone would call a bad trade). A verifier fitted on the
   *extended* feature set also sees how confident the CTC head is over the spotted span, what else
   in the request's list competes for the same stretch of audio, the shape of the keyword (length,
   pieces, digits, Latin letters) and whether something close to it is already in the text.
5. **Writing.** Accepted candidates are written over the span of the transcript that matches them
   best, with edge snapping so that no fragment of the old word is left behind.

The verifier is fitted per model and lives next to the weights:

| file | role |
|---|---|
| `models/<model>/tokenizer.json` | written by the export; without it the server falls back to `card` |
| `models/<model>/kws_verifier.json` | the verifier: its trees, its thresholds, and how the spotter ran when it was fitted (`spotter`). Without the file, fixed gates decide instead |
| `models/<model>/kws_verifier_stage1.json` | optional first stage that rejects obvious decoys before the transducer window is computed |
| `models/translit/` | optional transliterator shared by all models (`config.json`, `vocab.json`, `model.safetensors`) |

The two edge checkpoints come with their verifiers (extended feature set, with the first stage), so
the verified pipeline works for them as soon as the weights are exported.

### What to expect, and choosing the operating point

[thai-contextasr-bench](https://huggingface.co/datasets/wayu-ai/thai-contextasr-bench), full set
(2,062 utterances), scored with the benchmark's own scorer; the engine on a `c3-standard-8`, AMX
path, default decoding. The verifiers of the two edge checkpoints were fitted on candidates from a
private set of synthetic speech (scripted sentences in cloned voices): nothing of this benchmark was
used to fit them or to choose their thresholds. CER / entity recall in %, and in brackets the share
of the list's distractor entries that ended up in a transcript:

| | no list | `bias@0`: the spoken names | `bias@50`: the names + 50 distractors | `dis@50`: 50 distractors only |
|---|---|---|---|---|
| `typhoon-asr-edge` | 6.27 / 31.4 | 3.87 / 88.5 | 4.71 / 86.4 (0.02) | 6.32 (0.08) |
| `typhoon-asr-edge-streaming`, 0.96 s look-ahead | 6.80 / 30.2 | 4.34 / 88.4 | 5.20 / 85.6 (0.05) | 6.93 (0.12) |

These numbers are with [the transliterator](#the-transliterator) installed, which is what turns a
Latin entry into the Thai spellings it is pronounced as. A fresh checkout has only the rule-based
aliases; `bias@50` then gives 4.83 / 81.5 (0.01) for `typhoon-asr-edge` and 5.32 / 80.8 (0.03) for
the streaming checkpoint, about five points of recall less.

With a list ten times the size (`bias@500`: the spoken names + 500 distractors) `typhoon-asr-edge`
gives 4.98 / 81.0 (0.01) and the streaming checkpoint 5.49 / 78.1 (0.01); with 500 distractors and
no spoken name, 6.50 (0.03) and 7.05 (0.03). A name that is found is written the way the list
spells it in 97 % of the cases, and still in 93 % (94 % for the streaming checkpoint) when the
list deliberately spells it in the other script than the reference transcript (`flip@50`).

A verifier accepts a candidate whose probability reaches a threshold — `theta` for Thai entries,
`theta_latin` for entries with Latin letters, both stored in `kws_verifier.json`. The shipped values
(0.5 / 0.2 for `typhoon-asr-edge`, 0.6 / 0.2 for the streaming checkpoint) are on the careful side.
Lower thresholds find more of the names and write more names that were not said:

| thresholds, Thai / Latin | edge: `bias@50` | edge: `dis@50` | streaming: `bias@50` | streaming: `dis@50` |
|---|---|---|---|---|
| shipped | 4.71 / 86.4 (0.02) | 6.32 (0.08) | 5.20 / 85.6 (0.05) | 6.93 (0.12) |
| 0.3 / 0.1 | 4.64 / 88.1 (0.04) | 6.36 (0.11) | 5.11 / 88.7 (0.07) | 7.01 (0.20) |
| 0.1 / 0.05 | 4.60 / 89.9 (0.06) | 6.42 (0.17) | 5.08 / 91.2 (0.12) | 7.14 (0.30) |

`TYPHOON_KWS_THETA=0.3,0.1` (Thai, Latin; a single value serves both) sets them for a server or a
command without editing the file. Which point is right depends on the list: when most requests
contain one of the listed names, recall is worth more; when a long list rides on every request and
is mostly unspoken, false alarms are. The data a verifier is fitted on decides little here — over
the whole range above, the in-domain error rate of these two verifiers moves by less than 0.1 — so
measure on recordings and lists of your own if the choice matters. Read small differences on this
benchmark with care, too: two verifiers fitted on slightly different subsets of the same rows
differ by one to three points of recall here at an equal false-alarm rate, although nothing tells
them apart on the data they were fitted on.

### Fitting a verifier for your checkpoint

The verifier learns from the candidates the engine itself produces on a benchmark with bias lists.
[thai-contextasr-bench](https://huggingface.co/datasets/wayu-ai/thai-contextasr-bench) is a public
one in the format the tools read (`python baseline/prepare_data.py --sets contextasr`):

```bash
M=models/typhoon-asr-edge
# 1. dump one row per candidate: its features, and whether the entry really is in the utterance
engine/target/release/typhoon-asr spot --pipeline verified --model $M \
    --manifest data/contextasr/manifest.jsonl --lists data/contextasr/data/bias_lists.jsonl.gz \
    --conditions bias@50,dis@50 --base tdt --dump-features rows.jsonl --out dump_hyps.jsonl

# 2. fit and export the trees (even-numbered utterances train, odd ones are held out and reported)
uv run --with scikit-learn --with numpy python engine/tools/kws_verifier_fit.py \
    --rows rows.jsonl --label gold --featset extended --theta 0.3 --theta-latin 0.2 --out $M/kws_verifier.json
uv run --with scikit-learn --with numpy python engine/tools/kws_verifier_fit.py \
    --rows rows.jsonl --label gold --featset extended --mask-tdt --keep-gold 0.995 --out $M/kws_verifier_stage1.json

# 3. score every condition with the benchmark's own scorer
engine/target/release/typhoon-asr spot --pipeline verified --model $M \
    --manifest data/contextasr/manifest.jsonl --lists data/contextasr/data/bias_lists.jsonl.gz \
    --conditions none,bias@0,bias@50,dis@50 --base tdt --out hyps.jsonl --check
python data/contextasr/scorer/score.py --annotations data/contextasr/data/utterances.jsonl \
    --lists data/contextasr/data/bias_lists.jsonl.gz --hyps hyps.jsonl --out metrics.json
```

A verifier is only good for candidates made the way its training rows were. Each row therefore
says how the spotter ran for it, the fit copies that into the verifier file (`"spotter"`: the most
frames a path may wait on one character and the skip budget, `null` meaning no limit), and the
engine runs the spotter that way whenever it loads the file. A file without the entry was fitted
on the earlier, limited spotter (six frames, a quarter of the characters) and keeps it.
`spot --spot-max-gap N|none --spot-skip-div N|none` changes the limits for a dump; there is rarely
a reason to.

Three things about this stage are proved in Lean rather than measured
([../formal/README.md](../formal/README.md)): the spotter without a waiting limit runs the same
search as the original it was ported from; the upper bound that lets most surfaces of a long list
go unspotted never gives up one that would have passed the gate, whichever limits are set; and
after the verifier, only candidates at or above their threshold are written, never two on the same
frames, a candidate being displaced only by one at least as probable.

`--featset extended` fits on all 58 features, `base` on the first 38 (a verifier of either kind
loads; the engine computes the extended block only for a verifier that uses it). The fit grows all
`--iters` trees (300); `--early-stopping on` lets scikit-learn stop on a tenth of the rows. Keep the rows of
both list conditions, as step 1 dumps them: the extended features describe a candidate relative to
the rest of the request's list, so the verifier has to see lists that contain the spoken name
(`bias@50`) and lists that do not (`dis@50`). Fitted on the first kind alone, the verifier for
`typhoon-asr-edge` finds more names (recall 91.6 instead of 86.4 on the benchmark above) and writes
more than four times as many distractors into requests whose list has no spoken name (0.37 %
against 0.08 %).

`--theta` / `--theta-latin` are the acceptance thresholds for Thai and Latin entries. Do not take
them from the fit's own report, and do not choose them by decoding the utterances the verifier was
fitted on: boosted trees separate their own training rows almost perfectly, so every threshold
looks the same there. Either score step 3 on the held-out utterances for a few values
(`TYPHOON_KWS_THETA`), or let `--folds-out DIR` write five fold models and decode each fold's
utterances with the model that did not see them (`TYPHOON_KWS_VERIFIER=DIR/fold<k>.json`; the fold
of an utterance is `crc32(utt_id) % 5`). `--check` also runs every line through the code path the
server uses and counts the lines that differ (there should be none). The fit's export is verified
against scikit-learn on every training row.

### The transliterator

```bash
UVRUN="uv run --with torch --with pandas --with pyarrow --with huggingface_hub --with safetensors python"
$UVRUN engine/tools/translit_train.py train --dictionary OWNER/thai-english-transliteration-dictionary \
    --out models/translit --epochs 6 --device cuda                                            # or mps / cpu
$UVRUN engine/tools/translit_train.py predict Warorot "Khlong Toei"                          # try a few spellings
```

A 3 + 3 layer character Transformer (16 MB) trained on two public sets:
[pythainlp/thai-romanization-dataset](https://huggingface.co/datasets/pythainlp/thai-romanization-dataset)
(CC BY-SA 3.0), and a dictionary of 3.9k English loanwords with their Thai spellings — on the
Hugging Face Hub the dataset called `thai-english-transliteration-dictionary` (Apache 2.0), whose
repository id goes in `--dictionary`. It trains in minutes on a GPU. No weights are distributed
here. The pipeline works without it — the rule-based aliases and the entries' own spoken forms
remain.

## Checking the API against the offline path

`spot` writes the benchmark's `hyps.jsonl` offline; `kws_api_check.py` sends the same utterances
and lists through a running server and compares line by line, so a deployment can be shown to give
exactly the offline result:

```bash
python engine/tools/kws_api_check.py --url http://127.0.0.1:8080 --model typhoon-asr-edge \
    --manifest data/contextasr/manifest.jsonl --lists data/contextasr/data/bias_lists.jsonl.gz \
    --out hyps_api.jsonl --ref hyps.jsonl --stats api_stats.json
python engine/tools/kws_summary.py --md api_stats.json     # list size, hits, keyword time per condition
```

## From the command line

```bash
engine/target/release/typhoon-asr transcribe --model models/typhoon-asr-edge \
    --keywords 'ฉะเชิงเทรา,Typhoon' clip.wav
# or a file with one entry per line
engine/target/release/typhoon-asr transcribe --model models/typhoon-asr-edge \
    --keywords @names.txt clip.wav
```

`transcribe` uses the `card` recipe; the verified pipeline is reached through the server and
through `spot --pipeline verified`.

## Environment switches

`TYPHOON_KWS_DEBUG=1` prints how many keywords each pruning stage let through and the time of each
stage; `TYPHOON_KWS_NOPRUNE=1` aligns every keyword in full (same output, slower);
`TYPHOON_KWS_VERIFIER=path` and `TYPHOON_KWS_STAGE1=path|off` point at other verifier files;
`TYPHOON_KWS_THETA=thai[,latin]` replaces the thresholds stored in the verifier file.
