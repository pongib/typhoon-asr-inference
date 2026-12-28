//! Transcribe 16 kHz wav files with a PoopeyASR checkpoint, syllable by syllable:
//!
//!     cargo run --release --example poopey -- MODEL_DIR clip.wav [more.wav ...]
//!
//! With `--ref DIR` (a reference directory, as `typhoon-asr verify` reads it) every stage of
//! every clip found there is compared with the reference instead.
use std::path::{Path, PathBuf};
use typhoon_asr::poopey::{compare_with_reference, PoopeyModel};
use typhoon_asr::read_wav_16k;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut reference: Option<PathBuf> = None;
    let mut rest = Vec::new();
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        if a == "--ref" {
            reference = it.next().map(PathBuf::from);
        } else {
            rest.push(a);
        }
    }
    if rest.len() < 2 {
        anyhow::bail!("usage: poopey MODEL_DIR clip.wav [more.wav ...] [--ref DUMP_DIR]");
    }
    typhoon_asr::tune_allocator();
    typhoon_asr::pool::init(0);
    let model = PoopeyModel::load(Path::new(&rest[0]))?;
    eprintln!("{:.1}M parameters, backend {}", model.n_params() as f64 / 1e6, model.backend());
    for clip in &rest[1..] {
        let samples = read_wav_16k(Path::new(clip))?;
        match &reference {
            None => {
                let out = model.transcribe(&samples)?;
                println!("{clip}\t{:.0} ms\t{}", out.timing.total_ms, out.text);
                for s in &out.syllables {
                    println!("  {:6.2} {:6.2}  {}", s.start, s.end, s.text);
                }
            }
            Some(dir) => {
                let name = Path::new(clip).file_stem().unwrap().to_string_lossy().to_string();
                let (out, taps) = model.transcribe_tapped(&samples)?;
                println!("{name}: {}", out.text);
                for d in compare_with_reference(&taps, &dir.join(format!("{name}.safetensors")))? {
                    println!("  {:8} {:>5}x{:<5} max |diff| {:.2e} (reference up to {:.2e}) at {:?}", d.stage, d.shape.0, d.shape.1, d.max_abs_diff, d.ref_max_abs, d.at);
                }
            }
        }
    }
    Ok(())
}
