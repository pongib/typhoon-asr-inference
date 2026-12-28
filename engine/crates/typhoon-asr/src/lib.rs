//! A from-scratch CPU inference engine for the Typhoon ASR FastConformer family (NVIDIA NeMo
//! checkpoints, Thai). One binary serves every model of the family; the sizes come from each
//! model's `config.json`:
//!
//! * RNN-T checkpoints such as `typhoon-asr-realtime` - 115M parameters, 17 layers x 512, RNN-T
//!   transducer head
//! * hybrid checkpoints - e.g. 33M parameters, 16 layers x 256, a TDT transducer head (primary)
//!   plus a CTC head (frame-synchronous log-probs for keyword spotting)
//! * cache-aware streaming checkpoints - a hybrid trained with chunked-limited attention (e.g.
//!   0.48 s look-ahead) and causal convolutions: the same engine with the chunk mask offline,
//!   `StreamSession` chunk by chunk
//!
//! Pipeline: wav -> log-mel (features) -> 8x dw-striding subsampling -> Conformer layers
//! (rel-pos MHSA) -> greedy transducer decode (LSTM prediction net + joint, with duration logits
//! for TDT) or CTC greedy -> SentencePiece detok.
//!
//! A second model family has a module of its own, [`poopey`]: Paxa PoopeyASR (Thai and English,
//! a time span for every syllable), whole clips, a live stream and word boost.
//!
//! The package is also what `cargo install typhoon-asr` installs: the command line
//! (`typhoon-asr`) and the server (`typhoon-asr-server`) are its two programs, behind
//! the default features `cli` and `server`. As a library:
//!
//! ```no_run
//! use std::path::Path;
//! use typhoon_asr::{read_wav_16k, Model};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = Model::load(Path::new("models/typhoon-asr-realtime"))?;
//! let samples = read_wav_16k(Path::new("clip.wav"))?; // or any mono f32 samples at 16 kHz
//! println!("{}", model.transcribe(&samples)?.text);
//! # Ok(())
//! # }
//! ```

#[cfg(target_os = "macos")]
pub mod accel;
pub mod aligned;
pub mod amx;
pub mod decoder;
pub mod encoder;
pub mod f32k;
pub mod i8k;
pub mod fastmath;
pub mod features;
pub mod kws;
pub mod kwspot;
pub mod model;
pub mod patch;
pub mod pipeline;
pub mod pool;
pub mod poopey;
pub mod precision;
pub mod profile;
pub mod score;
pub mod sgemm;
pub mod spm;
pub mod stream;
pub mod subsampling;
pub mod tensor;
pub mod tokenizer;
pub mod translit;
pub mod translit_nn;
pub mod transplant;
pub mod verify;
pub mod weights;
pub mod xsim;

pub use decoder::Decoded;
pub use kws::{parse_list, Entry, Hit, Keyword};
pub use model::{read_wav_16k, Boost, Head, Model, ModelInfo, StreamCfg, Timing, Transcript};
pub use stream::{Emitted, StreamSession};

/// Keep freed activation buffers inside the heap instead of mmap/munmap-ing them on every
/// layer (glibc's default 128 KB mmap threshold costs ~8 % of a transcription in page faults).
/// No-op on non-glibc targets.
pub fn tune_allocator() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::mallopt(libc::M_MMAP_THRESHOLD, 1 << 30);
        libc::mallopt(libc::M_TRIM_THRESHOLD, 1 << 31);
        libc::mallopt(libc::M_TOP_PAD, 256 << 20);
    }
}
