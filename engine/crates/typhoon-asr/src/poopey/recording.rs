//! Recordings of any length through a PoopeyASR checkpoint, as the model's reference package
//! reads them (`poopeyasr/api.py`): the model was trained and tested on clips of at most 30 s,
//! so a longer recording is cut at pauses and read piece by piece. Also from the package: the
//! last syllable of a piece ends where its speech ends (the model lets it run to the end of the
//! sound), and a vowel written before its consonant is moved to the syllable it is spoken in.

use super::boost::WordBoost;
use super::mel::SR;
use super::{PoopeyModel, PoopeyTranscript, Syllable};
use crate::model::Timing;
use anyhow::Result;
use std::sync::Arc;

/// the longest clip the model was trained and tested on
pub const MAX_S: f64 = 30.0;
/// a long recording is cut at the quietest point between `MIN_S` and `MAX_S` into each piece
pub const MIN_S: f64 = 15.0;

/// root mean square of each whole window of `hop` samples
fn levels(x: &[f32], hop: usize) -> Vec<f32> {
    x.chunks_exact(hop).map(|w| (w.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / hop as f64).sqrt() as f32).collect()
}

/// Sample positions `[0, .., len]` that cut a long recording into pieces of at most 30 s, each
/// cut at the quietest 0.1 s between 15 s and 30 s into its piece.
pub fn cut_points(wav: &[f32]) -> Vec<usize> {
    let (n, hop) = (wav.len(), SR / 10);
    let (max, min) = ((MAX_S * SR as f64) as usize, (MIN_S * SR as f64) as usize);
    let mut cuts = vec![0usize];
    loop {
        let at = *cuts.last().expect("starts with 0");
        if n - at <= max {
            break;
        }
        let (a, b) = (at + min, at + max - hop);
        let e = levels(&wav[a..b - (b - a) % hop], hop);
        let mut best = 0;
        for (i, v) in e.iter().enumerate() {
            if *v < e[best] {
                best = i;
            }
        }
        cuts.push(a + best * hop + hop / 2);
    }
    cuts.push(n);
    cuts
}

/// `x` to two decimals as Python's `round(x, 2)` gives it: the two-decimal number nearest to the
/// exact value of the double (7.175 is stored a little below and becomes 7.17, where
/// multiplying by 100 first would round it up).
pub fn round2(x: f64) -> f64 {
    format!("{x:.2}").parse().unwrap_or(x)
}

/// `numpy.percentile(v, p)` (linear) of values sorted ascending
fn percentile(sorted: &[f32], p: f64) -> f64 {
    let pos = p / 100.0 * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let t = pos - lo as f64;
    let (a, b) = (sorted[lo] as f64, sorted[(lo + 1).min(sorted.len() - 1)] as f64);
    if t >= 0.5 {
        b - (b - a) * (1.0 - t)
    } else {
        a + (b - a) * t
    }
}

/// The time (seconds) speech stops in `wav` between `start` and `end`: 0.1 s after the last
/// 20 ms window louder than halfway (in dB) between the recording's quiet and the loudest
/// window from `start` to `end`. The quiet is the 10th percentile of the 30 s before `end`,
/// digital silence left out; the bar is at least 6 dB above it and at most 40 dB under the
/// loudest.
pub fn speech_end(wav: &[f32], start: f64, end: f64) -> f64 {
    speech_end_at(wav, 0, start, end)
}

/// `speech_end` over the end of a recording: `wav` holds its samples from sample `off` on (a
/// stream keeps the last half minute). Windows that begin before `off` are left out.
pub fn speech_end_at(wav: &[f32], off: usize, start: f64, end: f64) -> f64 {
    let (win_s, hold_s) = (0.02, 0.1);
    let hop = (SR as f64 * win_s) as usize;
    // the levels of the windows from a to b that are in `wav`, and how many windows were left out
    let level = |a: f64, b: f64| -> (Vec<f32>, usize) {
        let at = |t: f64| ((t * SR as f64) as i64).max(0) as usize;
        let (a, b) = (at(a), at(b).min(off + wav.len()));
        let skip = if a < off { (off - a).div_ceil(hop) } else { 0 };
        let a = a + skip * hop;
        if b <= a {
            return (Vec::new(), skip);
        }
        (levels(&wav[a - off..b - off], hop), skip)
    };
    let (e, skip) = level(start, end);
    let top = e.iter().copied().fold(0f32, f32::max);
    if e.len() < 2 || top == 0.0 {
        return end;
    }
    let top = top as f64;
    let mut ctx: Vec<f32> = level(end - 30.0, end).0.into_iter().filter(|v| *v > 1e-6).collect();
    ctx.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let quiet = if ctx.is_empty() { 0.0 } else { percentile(&ctx, 10.0) };
    let bar = (top * 0.01).max(2.0 * quiet).max((top * quiet).sqrt()) as f32;
    match e.iter().rposition(|v| *v >= bar) {
        None => end,
        Some(i) => end.min(round2(start + (skip + i + 1) as f64 * win_s + hold_s)),
    }
}

/// เ แ โ ใ ไ: written before the consonant they are spoken after
const LEAD: [char; 5] = ['\u{0e40}', '\u{0e41}', '\u{0e42}', '\u{0e43}', '\u{0e44}'];

/// The syllables, each vowel written before its consonant (เ แ โ ใ ไ) moved from the end of one
/// syllable to the next, where it is spoken: the model writes "ว่าเ" "ปลือก" for "ว่า"
/// "เปลือก". The text as a whole does not change.
pub fn tidy(syllables: &[Syllable]) -> Vec<Syllable> {
    let mut out: Vec<Syllable> = syllables.iter().filter(|s| !s.text.is_empty()).cloned().collect();
    for i in 0..out.len().saturating_sub(1) {
        let t = &out[i].text;
        let keep = t.trim_end_matches(LEAD).len();
        let next_is_consonant = out[i + 1].text.chars().next().is_some_and(|c| ('\u{0e01}'..='\u{0e2e}').contains(&c));
        if keep < t.len() && next_is_consonant {
            let moved = out[i].text.split_off(keep);
            out[i + 1].text.insert_str(0, &moved);
            if keep == 0 {
                // nothing left: its time goes to the syllable it joined
                out[i + 1].start = out[i].start;
            }
        }
    }
    out.retain(|s| !s.text.is_empty());
    out
}

impl PoopeyModel {
    /// A recording of any length: cut at pauses into pieces of at most 30 s (`cut_points`), each
    /// read whole (with boost words when given), the texts joined with a space. The last
    /// syllable of a piece ends where its speech ends, and the syllables are tidied (`tidy`).
    /// A clip of up to 30 s gives the text of `transcribe`.
    pub fn recognize(&self, samples: &[f32], boost: Option<&Arc<WordBoost>>) -> Result<PoopeyTranscript> {
        let cuts = cut_points(samples);
        let mut out = PoopeyTranscript { text: String::new(), syllables: Vec::new(), n_mel_frames: 0, n_frames: 0, n_syllables: 0, n_places: 0, timing: Timing::default() };
        let mut texts: Vec<String> = Vec::new();
        for w in cuts.windows(2) {
            let (a, b) = (w[0], w[1]);
            let piece = &samples[a..b];
            let mut r = self.transcribe_with(piece, boost)?;
            if !r.text.is_empty() {
                texts.push(r.text.trim().to_string());
            }
            if let Some(last) = r.syllables.last_mut() {
                last.end = speech_end(piece, last.start, last.end);
            }
            // a piece's last frame may reach past its cut
            let (t0, t1) = (a as f64 / SR as f64, b as f64 / SR as f64);
            out.syllables.extend(r.syllables.into_iter().map(|s| Syllable { start: round2((s.start + t0).min(t1)), end: round2((s.end + t0).min(t1)), text: s.text }));
            out.n_mel_frames += r.n_mel_frames;
            out.n_frames += r.n_frames;
            out.n_syllables += r.n_syllables;
            out.n_places += r.n_places;
            out.timing.feat_ms += r.timing.feat_ms;
            out.timing.enc_ms += r.timing.enc_ms;
            out.timing.dec_ms += r.timing.dec_ms;
            out.timing.total_ms += r.timing.total_ms;
        }
        out.text = texts.join(" ");
        out.syllables = tidy(&out.syllables);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syl(start: f64, end: f64, text: &str) -> Syllable {
        Syllable { start, end, text: text.to_string() }
    }

    #[test]
    fn two_decimals_as_the_reference_rounds() {
        // (value, Python's round(value, 2))
        for (x, want) in [(7.175, 7.17), (1.595, 1.59), (5.635, 5.63), (2.675, 2.67), (0.125, 0.12), (0.375, 0.38), (1.005, 1.0), (0.005, 0.01), (7.18, 7.18), (1234.565, 1234.57)] {
            assert_eq!(round2(x), want, "{x}");
        }
    }

    #[test]
    fn a_leading_vowel_goes_to_its_syllable() {
        let got = tidy(&[syl(0.0, 0.2, "ว่าเ"), syl(0.2, 0.5, "ปลือก"), syl(0.5, 0.6, "แ"), syl(0.6, 0.9, "ดง"), syl(0.9, 1.0, "เa")]);
        assert_eq!(got, vec![syl(0.0, 0.2, "ว่า"), syl(0.2, 0.5, "เปลือก"), syl(0.5, 0.9, "แดง"), syl(0.9, 1.0, "เa")]);
        // the text is the same before and after
        assert_eq!(got.iter().map(|s| s.text.as_str()).collect::<String>(), "ว่าเปลือกแดงเa");
    }

    #[test]
    fn a_long_recording_is_cut_at_its_quietest_tenth() {
        // 70 s of a tone, silent for 0.3 s from 20.0 s and from 47.0 s
        let mut wav: Vec<f32> = (0..70 * SR).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        for at in [20 * SR, 47 * SR] {
            for v in wav[at..at + 3 * SR / 10].iter_mut() {
                *v = 0.0;
            }
        }
        // the first silent window on each piece's grid (0.1 s steps from 15 s into it), cut in its middle
        assert_eq!(cut_points(&wav), vec![0, 20 * SR + 800, 47 * SR + 1600, 70 * SR]);
        assert_eq!(cut_points(&wav[..30 * SR]), vec![0, 30 * SR]);
        assert_eq!(cut_points(&[]), vec![0, 0]);
    }

    #[test]
    fn the_last_syllable_ends_with_its_speech() {
        // 2 s: a tone for 0.5 s from 0.4 s, quiet noise elsewhere
        let wav: Vec<f32> = (0..2 * SR)
            .map(|i| {
                let noise = (((i as u64 * 2654435761) % 1000) as f32 / 1000.0 - 0.5) * 0.002;
                if (6400..14400).contains(&i) { (i as f32 * 0.3).sin() * 0.3 + noise } else { noise }
            })
            .collect();
        assert_eq!(speech_end(&wav, 0.4, 2.0), 1.0); // 0.9 s and the hold
        assert_eq!(speech_end(&wav, 1.0, 2.0), 2.0); // nothing stands out: as it was
        assert_eq!(speech_end(&[0.0; 32000], 0.0, 2.0), 2.0);
    }
}
