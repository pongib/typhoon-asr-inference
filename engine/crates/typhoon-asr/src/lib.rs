//! Thai speech recognition on plain CPUs: the Typhoon ASR inference engine.
//!
//! This package is what `cargo install typhoon-asr` installs: the command line
//! (`typhoon-asr-edge`) and the server (`typhoon-asr-edge-server`). As a dependency it is the
//! engine's library, [`typhoon_asr_edge`], re-exported whole:
//!
//! ```no_run
//! use std::path::Path;
//! use typhoon_asr::{read_wav_16k, Model};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = Model::load(Path::new("models/typhoon-asr-realtime"))?;
//! let samples = read_wav_16k(Path::new("clip.wav"))?;
//! println!("{}", model.transcribe(&samples)?.text);
//! # Ok(())
//! # }
//! ```
//!
//! A program that only needs the library can depend on `typhoon-asr-edge` directly and leave out
//! what the two programs bring along (an HTTP stack, an argument parser).
pub use typhoon_asr_edge::*;
