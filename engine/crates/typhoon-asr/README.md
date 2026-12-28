# typhoon-asr

Thai speech recognition on plain CPUs: a Rust inference engine for the
[Typhoon ASR](https://huggingface.co/typhoon-ai/typhoon-asr-edge) models. No Python or GPU
needed, the same accuracy as NeMo, several times faster.

```bash
cargo install typhoon-asr --locked
```

installs two programs:

| program | what it is |
|---|---|
| `typhoon-asr` | the command line: `transcribe`, `bench`, `batch`, `stream`, `spot`, `verify` |
| `typhoon-asr-server` | the HTTP and WebSocket server: an OpenAI-shaped endpoint, live streaming, several models in one process |

They read a model directory, which is made once from a checkpoint on Hugging Face (the only step
that needs Python). With `typhoon-asr-edge`, the 33M model:

```bash
HF=https://huggingface.co/typhoon-ai/typhoon-asr-edge
REPO=https://raw.githubusercontent.com/pongib/typhoon-asr-inference/main
curl -L -O $HF/resolve/main/typhoon_asr_edge.nemo
curl -L -O $REPO/engine/tools/export_weights.py
pip install torch numpy safetensors sentencepiece pyyaml
python export_weights.py typhoon_asr_edge.nemo models/typhoon-asr-edge

# optional, for keyword boosting: the verifiers fitted for this checkpoint
for f in kws_verifier.json kws_verifier_stage1.json; do
    curl -L -o models/typhoon-asr-edge/$f $REPO/models/typhoon-asr-edge/$f
done
```

Then, with 16 kHz mono wav files:

```bash
typhoon-asr transcribe --model models/typhoon-asr-edge clip.wav
typhoon-asr-server --models-dir models --workers 4
curl -s --data-binary @clip.wav localhost:8080/v1/transcribe
```

The 115M `typhoon-asr-realtime` is exported the same way (`typhoon-asr-realtime.nemo` in its
Hugging Face repository, to `models/typhoon-asr-realtime`), and one server holds both.

`cargo install` compiles for a generic CPU of the platform, and the kernels (AMX and AVX-512, or
Accelerate and NEON) are picked at start-up. The numbers in the repository were measured with a
build for the machine itself: `RUSTFLAGS="-C target-cpu=native" cargo install typhoon-asr
--locked`.

## As a library

The same package is the engine's library. A project that only wants the library turns the
default features off and leaves out what the two programs need (an argument parser, an HTTP
stack):

```toml
[dependencies]
typhoon-asr = { version = "0.1", default-features = false }
```

```rust
use std::path::Path;
use typhoon_asr::{read_wav_16k, Model};

let model = Model::load(Path::new("models/typhoon-asr-edge"))?;
let samples = read_wav_16k(Path::new("clip.wav"))?; // or any mono f32 samples at 16 kHz
let transcript = model.transcribe(&samples)?;
println!("{}", transcript.text); // also: tokens, frames, timing
```

| feature | default | what it adds |
|---|---|---|
| `cli` | on | the `typhoon-asr` program |
| `server` | on | the `typhoon-asr-server` program |

The engine also runs Paxa PoopeyASR (Thai and English, a time span for every syllable; module
`typhoon_asr::poopey`): the model repository as downloaded is the model directory.

Models, benchmarks, the server's API, keyword boosting and how the engine is checked against NeMo:
[github.com/pongib/typhoon-asr-inference](https://github.com/pongib/typhoon-asr-inference).
The code is licensed under the Apache License 2.0; the PoopeyASR module is a port of that model's
reference code by Paxa Labs (NOTICE). The checkpoints are not part of this package; they have
their own licence (see their model cards).
