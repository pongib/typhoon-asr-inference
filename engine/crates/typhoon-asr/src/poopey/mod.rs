//! PoopeyASR checkpoints (Paxa PoopeyASR, Thai and English, arXiv 2612.05198): a second model
//! family beside the FastConformer one. The model directory is the model repository as it is
//! downloaded (`config.json` and `model.safetensors`; no export step). Nothing here touches the
//! FastConformer path: the two families share the linear kernels, the thread pool and the
//! programs around them, and nothing else.
//!
//! ```no_run
//! use std::path::Path;
//! use typhoon_asr::{poopey::PoopeyModel, read_wav_16k};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = PoopeyModel::load(Path::new("models/paxa-poopeyasr-50m"))?;
//! let out = model.transcribe(&read_wav_16k(Path::new("clip.wav"))?)?;
//! println!("{}", out.text);
//! for s in &out.syllables {
//!     println!("{:.2}-{:.2} {}", s.start, s.end, s.text);
//! }
//! # Ok(())
//! # }
//! ```
//!
//! The weights are not part of this repository and are not downloaded by it: they are published
//! by their authors under their own licence (CC BY-SA 4.0 at the time of writing).

pub mod boost;
pub mod mel;
pub mod net;
pub mod recording;
pub mod stream;

use crate::model::Timing;
use crate::tensor::Mat;
use crate::weights::Weights;
use anyhow::{anyhow, Context, Result};
use serde::Deserialize;
use std::path::Path;
use std::time::Instant;

pub use boost::WordBoost;
pub use net::Taps;
pub use recording::{cut_points, round2, speech_end, speech_end_at, tidy};
pub use stream::{PoopeyStream, StreamText};

#[derive(Debug, Clone, Deserialize)]
pub struct CutCfg {
    /// widths of the boundary classifier's hidden layers
    #[serde(deserialize_with = "one_or_many")]
    pub hidden: Vec<usize>,
}

fn one_or_many<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Vec<usize>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum V {
        One(usize),
        Many(Vec<usize>),
    }
    Ok(match V::deserialize(d)? {
        V::One(n) => vec![n],
        V::Many(v) => v,
    })
}

fn default_chunk_ms() -> usize {
    640
}

/// `config.json` of a PoopeyASR checkpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct PoopeyCfg {
    /// frame encoder: width, blocks, heads
    pub df: usize,
    pub lf: usize,
    pub hf: usize,
    /// syllable encoder
    pub db: usize,
    pub lb: usize,
    pub hb: usize,
    /// character decoder
    pub dc: usize,
    pub lc: usize,
    pub hc: usize,
    /// queries of the attention pooling
    pub nq: usize,
    /// character places of a syllable: `up`, two more for every 12 frames, at most `upmax`
    pub up: usize,
    pub upmax: usize,
    /// characters beside the blank
    pub nch: usize,
    pub chars: Vec<String>,
    pub cut: CutCfg,
    #[serde(default = "default_chunk_ms")]
    pub chunk_ms: usize,
    #[serde(default)]
    pub sample_rate: Option<usize>,
}

/// Whether a model directory holds a PoopeyASR checkpoint (its `config.json` has this family's keys).
pub fn is_poopey_dir(dir: &Path) -> bool {
    std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .is_some_and(|v| v.get("df").is_some() && v.get("chars").is_some() && v.get("encoder").is_none())
}

#[derive(Debug, Clone, serde::Serialize, PartialEq)]
pub struct Syllable {
    /// seconds from the start of the audio (frames of 20 ms, so two decimals)
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PoopeyTranscript {
    pub text: String,
    /// the syllables that wrote something, in order
    pub syllables: Vec<Syllable>,
    pub n_mel_frames: usize,
    /// frames of 20 ms
    pub n_frames: usize,
    /// syllables the clip was cut into (those without text included)
    pub n_syllables: usize,
    /// character places read
    pub n_places: usize,
    pub timing: Timing,
}

pub struct PoopeyModel {
    pub cfg: PoopeyCfg,
    pub mel: mel::Mel,
    pub net: net::Net,
    /// linear layers on the AMX bf16 path / on Accelerate (Apple Silicon)
    pub amx_layers: usize,
    pub accel_layers: usize,
    /// linear layers in 8 bits (`TYPHOON_PRECISION=int8`)
    pub int8_layers: usize,
}

/// A frame of the frame encoder, in seconds.
pub const FRAME_S: f32 = 0.02;

/// The frames that end a syllable, from the boundary classifier's output `j` for every frame
/// (`cut` has a row for each frame that has a verdict). `last`: the clip ends with these frames,
/// and a clip without any end is one syllable.
pub fn ends_of(cut: &Mat, j: usize, last: bool, frames: usize) -> Vec<usize> {
    let mut e: Vec<usize> = (0..cut.rows).filter(|r| cut.row(*r)[j] > 0.0).collect();
    if last && e.is_empty() && frames > 0 {
        e.push(frames - 1);
    }
    e
}

/// The frames of each syllable when the clip is whole: syllable k runs from the frame after
/// end k - 1 to end k, and the last one takes the frames to the clip's end.
pub fn bounds_of(ends: &[usize], frames: usize) -> Vec<(usize, usize)> {
    let k = ends.len();
    (0..k).map(|j| (if j > 0 { ends[j - 1] + 1 } else { 0 }, if j + 1 < k { ends[j] + 1 } else { frames })).collect()
}

/// CTC over the places in order: a place's best character is written when it is not the blank
/// (0), not the unknown (1) and not the one before it; each character goes to its place's
/// syllable. Returns the text of every syllable that wrote something, by syllable index.
pub fn collapse(chars: &[String], best: &[usize], slot: &[usize]) -> Vec<(usize, String)> {
    let mut per: Vec<(usize, String)> = Vec::new();
    let mut prev = 0;
    for (&t, &k) in best.iter().zip(slot) {
        if t != prev && t > 1 {
            match per.last_mut() {
                Some((s, text)) if *s == k => text.push_str(&chars[t]),
                _ => per.push((k, chars[t].clone())),
            }
        }
        prev = t;
    }
    per
}

/// Frame index -> seconds, to the two decimals a 20 ms frame has.
pub fn frame_time(frame: usize) -> f64 {
    (frame as f64 * FRAME_S as f64 * 100.0).round() / 100.0
}

impl PoopeyModel {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg_path = dir.join("config.json");
        let cfg: PoopeyCfg = serde_json::from_str(&std::fs::read_to_string(&cfg_path).with_context(|| format!("read {}", cfg_path.display()))?)
            .with_context(|| format!("{}: not a PoopeyASR config", cfg_path.display()))?;
        if cfg.sample_rate.unwrap_or(mel::SR) != mel::SR {
            return Err(anyhow!("{}: sample_rate {:?}, the engine reads 16 kHz", cfg_path.display(), cfg.sample_rate));
        }
        if cfg.chars.len() != cfg.nch + 1 {
            return Err(anyhow!("{}: {} characters for nch = {}", cfg_path.display(), cfg.chars.len(), cfg.nch));
        }
        let w = Weights::open(&dir.join("model.safetensors"))?;
        let mut net = net::Net::load(&w, cfg.clone())?;
        let (mut amx_layers, mut accel_layers, mut int8_layers) = (0, 0, 0);
        if crate::precision::int8() {
            for l in net.linears() {
                int8_layers += l.enable_int8() as usize;
            }
        } else if crate::amx::amx_available() {
            for l in net.linears() {
                amx_layers += l.enable_amx() as usize;
            }
        } else {
            for l in net.linears() {
                accel_layers += l.enable_accelerate(true) as usize;
            }
        }
        Ok(PoopeyModel { cfg, mel: mel::Mel::new(), net, amx_layers, accel_layers, int8_layers })
    }

    pub fn n_params(&self) -> usize {
        self.net.n_params
    }

    pub fn backend(&self) -> String {
        if self.int8_layers > 0 {
            format!("int8 ({}, {} linears W8A8)", crate::i8k::kernels(), self.int8_layers)
        } else if self.amx_layers > 0 {
            format!("amx-bf16 ({} linears)", self.amx_layers)
        } else if self.accel_layers > 0 {
            match crate::f32k::isa() {
                Some(isa) if cfg!(not(target_os = "macos")) => format!("f32 (packed {}, {} linears)", isa.name(), self.accel_layers),
                _ => format!("f32 (Accelerate, {} linears)", self.accel_layers),
            }
        } else {
            "f32".to_string()
        }
    }

    /// The whole clip in view: 16 kHz mono samples -> text and syllables. The model was trained
    /// on clips of at most 30 s; `recognize` takes recordings of any length.
    pub fn transcribe(&self, samples: &[f32]) -> Result<PoopeyTranscript> {
        self.run(samples, None, None)
    }

    /// `transcribe`, the characters picked with boost words when some are given.
    pub fn transcribe_with(&self, samples: &[f32], boost: Option<&std::sync::Arc<WordBoost>>) -> Result<PoopeyTranscript> {
        self.run(samples, boost.filter(|b| !b.is_empty()), None)
    }

    /// The boost words of a list for this model's characters, each character worth `score`
    /// (`boost::SCORE` unless you have a reason).
    pub fn word_boost<S: AsRef<str>>(&self, words: &[S], score: f64) -> std::sync::Arc<WordBoost> {
        std::sync::Arc::new(WordBoost::from_list(words, score, &self.cfg.chars))
    }

    /// A live stream over this model (`stream::PoopeyStream`).
    pub fn stream(&self) -> PoopeyStream<'_> {
        PoopeyStream::new(self)
    }

    /// `transcribe`, with the activations after every stage (under the names `verify` reads
    /// from a reference file).
    pub fn transcribe_tapped(&self, samples: &[f32]) -> Result<(PoopeyTranscript, Taps)> {
        let mut taps = Taps::new();
        let tr = self.run(samples, None, Some(&mut taps))?;
        Ok((tr, taps))
    }

    fn run(&self, samples: &[f32], boost: Option<&std::sync::Arc<WordBoost>>, mut taps: Option<&mut Taps>) -> Result<PoopeyTranscript> {
        let t0 = Instant::now();
        let mel = self.mel.clip(samples);
        let feat_ms = t0.elapsed().as_secs_f64() * 1e3;
        let n = mel.rows;
        let mut out = PoopeyTranscript { text: String::new(), syllables: Vec::new(), n_mel_frames: n, n_frames: 0, n_syllables: 0, n_places: 0, timing: Timing::default() };
        if n < 2 {
            out.timing.feat_ms = feat_ms;
            out.timing.total_ms = feat_ms;
            return Ok(out);
        }
        if let Some(t) = taps.as_deref_mut() {
            t.push(("mel".to_string(), mel.clone()));
        }
        let t1 = Instant::now();
        let h = self.net.frames(&mel, taps.as_deref_mut());
        let enc_ms = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = Instant::now();
        let frames = h.rows;
        let cut = self.net.cut(&h, true);
        let ends = ends_of(&cut, 0, true, frames);
        let bounds = bounds_of(&ends, frames);
        if let Some(t) = taps.as_deref_mut() {
            t.push(("cut".to_string(), cut));
            t.push(("ends".to_string(), Mat::from_vec(ends.len(), 1, ends.iter().map(|e| *e as f32).collect())));
        }
        let reading = self.net.read(&h, &bounds, taps.as_deref_mut());
        let best: Vec<usize> = match boost {
            None => (0..reading.logits.rows).map(|r| crate::tensor::argmax(reading.logits.row(r))).collect(),
            Some(b) => {
                let mut search = boost::Search::new(b.clone());
                for r in 0..reading.logits.rows {
                    search.extend(reading.logits.row(r));
                }
                search.path().into_iter().map(|t| t as usize).collect()
            }
        };
        if let Some(t) = taps.as_deref_mut() {
            t.push(("tokens".to_string(), Mat::from_vec(best.len(), 1, best.iter().map(|b| *b as f32).collect())));
            t.push(("slots".to_string(), Mat::from_vec(reading.slot.len(), 1, reading.slot.iter().map(|b| *b as f32).collect())));
        }
        for (k, text) in collapse(&self.cfg.chars, &best, &reading.slot) {
            out.text.push_str(&text);
            out.syllables.push(Syllable { start: frame_time(bounds[k].0), end: frame_time(bounds[k].1), text });
        }
        out.n_frames = frames;
        out.n_syllables = bounds.len();
        out.n_places = best.len();
        let dec_ms = t2.elapsed().as_secs_f64() * 1e3;
        out.timing = Timing { feat_ms, enc_ms, dec_ms, kws_ms: 0.0, total_ms: t0.elapsed().as_secs_f64() * 1e3 };
        Ok(out)
    }
}

/// One stage of a clip against its reference: the largest absolute difference and where it is.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StageDiff {
    pub stage: String,
    pub shape: (usize, usize),
    pub max_abs_diff: f32,
    /// largest magnitude in the reference, to read the difference against
    pub ref_max_abs: f32,
    pub at: (usize, usize),
}

/// Compare the taps of one clip with a reference file: the same stages, computed by the model's
/// own `infer.py`. A stage whose shape differs is an error (the cut points differ, and nothing
/// after them can be compared).
pub fn compare_with_reference(taps: &Taps, reference: &Path) -> Result<Vec<StageDiff>> {
    let w = Weights::open(reference)?;
    let mut out = Vec::new();
    for (name, m) in taps {
        if !w.has(name) {
            continue;
        }
        let shape = w.shape(name)?;
        let want = w.get(name)?;
        let (rows, cols) = match shape.as_slice() {
            [r] => (*r, 1),
            [r, c] => (*r, *c),
            other => return Err(anyhow!("{name}: reference has shape {other:?}")),
        };
        if (rows, cols) != (m.rows, m.cols) {
            return Err(anyhow!("{name}: {}x{} here, {rows}x{cols} in {}", m.rows, m.cols, reference.display()));
        }
        let (mut worst, mut at, mut peak) = (0f32, 0, 0f32);
        for (i, (a, b)) in m.data.iter().zip(&want).enumerate() {
            let d = (a - b).abs();
            if d > worst || d.is_nan() {
                worst = d;
                at = i;
            }
            peak = peak.max(b.abs());
        }
        out.push(StageDiff { stage: name.clone(), shape: (rows, cols), max_abs_diff: worst, ref_max_abs: peak, at: (at / cols.max(1), at % cols.max(1)) });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_collapse_keeps_repeats_apart_and_assigns_syllables() {
        let chars: Vec<String> = ["<blank>", "<unk>", " ", "a", "b"].iter().map(|s| s.to_string()).collect();
        //            a  a  _  a  b  unk b   (space)
        let best = [3, 3, 0, 3, 4, 1, 4, 2];
        let slot = [0, 0, 0, 1, 1, 1, 2, 2];
        let got = collapse(&chars, &best, &slot);
        assert_eq!(got, vec![(0, "a".to_string()), (1, "ab".to_string()), (2, "b ".to_string())]);
        // a repeat that runs over a syllable border is still one character
        assert_eq!(collapse(&chars, &[3, 3], &[0, 1]), vec![(0, "a".to_string())]);
    }

    #[test]
    fn bounds_cover_the_clip() {
        assert_eq!(bounds_of(&[4, 9], 12), vec![(0, 5), (5, 12)]);
        assert_eq!(bounds_of(&[11], 12), vec![(0, 12)]);
        let cut = Mat::from_vec(3, 2, vec![-1.0, 0.0, -2.0, 0.0, -0.5, 0.0]);
        assert_eq!(ends_of(&cut, 0, true, 3), vec![2]);
        assert!(ends_of(&cut, 0, false, 3).is_empty());
    }

    #[test]
    fn the_config_reads_one_width_or_several() {
        let base = r#"{"df":384,"lf":8,"hf":4,"db":512,"lb":10,"hb":8,"dc":256,"lc":2,"hc":4,"nq":4,"up":6,"upmax":12,"nch":2,"chars":["<blank>","<unk>","a"],"cut":{"hidden":HID}}"#;
        let a: PoopeyCfg = serde_json::from_str(&base.replace("HID", "512")).unwrap();
        let b: PoopeyCfg = serde_json::from_str(&base.replace("HID", "[1024, 512]")).unwrap();
        assert_eq!((a.cut.hidden, b.cut.hidden, a.chunk_ms), (vec![512], vec![1024, 512], 640));
    }
}
