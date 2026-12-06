# models/

One directory per exported model. `engine/tools/export_weights.py <checkpoint>.nemo models/<name>`
creates it ([docs/models.md](../docs/models.md)), and `<name>` is what the server calls the model.

```
models/<name>/model.safetensors      the weights (not tracked: hundreds of megabytes)
models/<name>/config.json            the hyper-parameters the engine sizes itself from
models/<name>/vocab.json             id -> SentencePiece piece
models/<name>/tokenizer.json         pieces, scores and normaliser: the text -> ids encoder
models/<name>/kws_verifier.json      optional, hybrid checkpoints: the keyword verifier
models/<name>/kws_verifier_stage1.json   optional: its first stage, which drops obvious non-matches early
models/translit/                     optional: the Latin -> Thai transliterator of the keyword pipeline
```

The `config.json`, `vocab.json` and `tokenizer.json` of the public checkpoints are tracked so
that the unit tests have a real tokenizer to check against and the configuration can be read
without downloading anything. They are byte for byte what the export writes, so exporting a
checkpoint here leaves `git status` clean.

For the two edge checkpoints the keyword verifiers are tracked as well: gradient-boosted trees
fitted on what this engine measures about keyword candidates of that checkpoint, so a verifier
belongs to the weights it was fitted for.

| directory | checkpoint file the tracked files were made from (sha256) |
|---|---|
| `typhoon-asr-edge/` | `5a66e44bf6467c91ca01898cd166c7c57dc1482f5da66026fc87102fd78aa3b9` |
| `typhoon-asr-edge-streaming/` | `a774f657929f1ddc014f2b66ac310ccdadfef09a01a6fbbb4c229f76d2daedc2` |

A checkpoint file with another hash is another model: export it again and fit its verifiers anew
([docs/keyword-boosting.md](../docs/keyword-boosting.md)).

These files are derived from
[typhoon-ai/typhoon-asr-edge](https://huggingface.co/typhoon-ai/typhoon-asr-edge),
[typhoon-ai/typhoon-asr-edge-streaming](https://huggingface.co/typhoon-ai/typhoon-asr-edge-streaming),
[typhoon-ai/typhoon-asr-realtime](https://huggingface.co/typhoon-ai/typhoon-asr-realtime) and
[typhoon-ai/typhoon-isan-asr-realtime](https://huggingface.co/typhoon-ai/typhoon-isan-asr-realtime)
by the Typhoon team. They are distributed under the licence of those checkpoints (see the model
cards for the current terms), not under the licence of the code.
