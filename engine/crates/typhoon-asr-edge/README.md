# typhoon-asr-edge

The library of the Typhoon ASR CPU inference engine: NeMo FastConformer checkpoints of the
[Typhoon ASR](https://huggingface.co/typhoon-ai/typhoon-asr-realtime) family (RNN-T, and hybrid
TDT + CTC) on plain CPUs, written from scratch in Rust. AMX bf16 kernels on Sapphire Rapids and
later, Accelerate and NEON on Apple Silicon, a portable f32 path elsewhere.

```rust
use std::path::Path;
use typhoon_asr_edge::{read_wav_16k, Model};

let model = Model::load(Path::new("models/typhoon-asr-realtime"))?;
let samples = read_wav_16k(Path::new("clip.wav"))?; // or any mono f32 samples at 16 kHz
let transcript = model.transcribe(&samples)?;
println!("{}", transcript.text); // also: tokens, frames, timing
```

A model directory is made once from a checkpoint with `engine/tools/export_weights.py` of the
repository. The command line and the server built on this library are the package
[`typhoon-asr`](https://crates.io/crates/typhoon-asr) (`cargo install typhoon-asr`).

Everything else — models, benchmarks, keyword boosting, verification against NeMo — is in the
repository: [github.com/pongib/typhoon-asr-inference](https://github.com/pongib/typhoon-asr-inference).
