//! `Model` is shared between threads: transcriptions that overlap give the result each would give
//! alone. Needs the exported weights of the public checkpoint (models/typhoon-asr-realtime); the
//! test is skipped when they are absent.
use std::path::Path;
use typhoon_asr_edge::Model;

/// Three seconds of deterministic noise with a tone: not speech, but the same samples every time.
fn samples(seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2654435761).max(1);
    (0..48_000)
        .map(|i| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            let noise = (x as f32 / u32::MAX as f32 - 0.5) * 0.2;
            noise + 0.3 * (i as f32 * 0.07 * (1.0 + seed as f32 * 0.1)).sin()
        })
        .collect()
}

#[test]
fn overlapping_transcriptions_equal_sequential_ones() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/typhoon-asr-realtime");
    if !dir.join("model.safetensors").exists() {
        eprintln!("skipped: {} has no weights", dir.display());
        return;
    }
    // more than one pool thread, so that a transcription uses parallel regions
    typhoon_asr_edge::pool::init(4);
    let model = Model::load(&dir).unwrap();
    let inputs: Vec<Vec<f32>> = (1..=4).map(samples).collect();
    let alone: Vec<Vec<usize>> = inputs.iter().map(|s| model.transcribe(s).unwrap().tokens).collect();
    std::thread::scope(|scope| {
        for (input, want) in inputs.iter().zip(&alone) {
            let model = &model;
            scope.spawn(move || {
                for _ in 0..3 {
                    assert_eq!(&model.transcribe(input).unwrap().tokens, want);
                }
            });
        }
    });
}
