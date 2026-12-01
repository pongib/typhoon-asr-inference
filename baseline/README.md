# baseline/

What the engine is measured against, and with.

| file | what it does |
|---|---|
| `prepare_data.py` | downloads the public test sets from Hugging Face into `data/<set>/` as 16 kHz wav files plus a `manifest.jsonl` |
| `bench_nemo.py` | the reference: NeMo on the same manifests — `--mode cer` (batched transcription), `latency` (one request at a time, per stage), `mp` (several processes under concurrent load) |
| `asr_metrics.py` | the CER definitions both engines are scored with |

```bash
python baseline/prepare_data.py --sets gs2_bench tvspeech contextasr
python baseline/bench_nemo.py --mode cer --nemo typhoon-asr-realtime.nemo \
    --manifest data/gs2_bench/manifest.jsonl --out nemo_cer_gs2.json
```

`prepare_data.py` needs `huggingface_hub pyarrow soundfile numpy`; `bench_nemo.py` needs an
environment with NeMo (the numbers in [docs/performance.md](../docs/performance.md) were made with
`nemo_toolkit[asr]` 3.0.0 and PyTorch 2.15.0 on CPU; the reference dumps for `verify` need NeMo
2.4, see [docs/verification.md](../docs/verification.md)). The engine's side of every comparison is
`typhoon-asr-edge bench` and `engine/tools/score.py`.

The test sets keep their own licences: read each dataset's card before using it for anything but
evaluation.
