//! The library in a dozen lines: load an exported model directory and transcribe wav files.
//!
//!   cargo run --release --example transcribe -- ../models/typhoon-asr-realtime clip.wav
use std::path::Path;
use typhoon_asr_edge::{read_wav_16k, Model};

// every allocation of 1 KB or more on a cache-line boundary, which the AMX kernels want (see `aligned`)
#[global_allocator]
static GLOBAL: typhoon_asr_edge::aligned::AlignedAlloc = typhoon_asr_edge::aligned::AlignedAlloc;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let model_dir = args.next().ok_or_else(|| anyhow::anyhow!("usage: transcribe <model-dir> <16 kHz wav>..."))?;
    typhoon_asr_edge::tune_allocator();
    // the threads one transcription may use; a server gives every request one thread instead (`init(1)`)
    typhoon_asr_edge::pool::init(typhoon_asr_edge::pool::default_threads());

    let model = Model::load(Path::new(&model_dir))?;
    eprintln!("backend: {}", model.backend());
    for wav in args {
        let samples = read_wav_16k(Path::new(&wav))?; // mono f32 in [-1, 1] at 16 kHz
        let t = model.transcribe(&samples)?;
        println!("{wav}\t{}\t({:.1} ms)", t.text, t.timing.total_ms);
    }
    Ok(())
}
