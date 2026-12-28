//! The log-mel front end of a PoopeyASR checkpoint: 16 kHz, a 400-sample Hann window every 160
//! samples, 128 mel bins (Slaney scale and area normalisation), log10 of the power, floored at
//! 8 below the clip's loudest value and mapped by (x + 4) / 4. Row m is centred on sample
//! m * 160; the signal is reflected at both ends, as `torch.stft(center=True)` does.
//!
//! Nothing is stored in the checkpoint for this stage: the window and the filters are computed
//! here the way the model's reference code computes them.

use crate::tensor::Mat;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const SR: usize = 16000;
pub const NFFT: usize = 400;
pub const HOP: usize = 160;
pub const NMEL: usize = 128;
const NBIN: usize = NFFT / 2 + 1;
/// a clip's rows are floored this far below its loudest value
const RANGE: f32 = 8.0;

pub struct Mel {
    fft: Arc<dyn RealToComplex<f32>>,
    window: Vec<f32>,
    /// for every mel bin: its first FFT bin and its weights over the bins from there
    filters: Vec<(usize, Vec<f32>)>,
}

fn hz_to_mel(f: f64) -> f64 {
    if f >= 1000.0 {
        15.0 + (f.max(1e-10) / 1000.0).ln() / (6.4f64.ln() / 27.0)
    } else {
        3.0 * f / 200.0
    }
}

fn mel_to_hz(m: f64) -> f64 {
    if m >= 15.0 {
        1000.0 * ((6.4f64.ln() / 27.0) * (m - 15.0)).exp()
    } else {
        200.0 * m / 3.0
    }
}

/// `numpy.linspace(a, b, n)`
fn linspace(a: f64, b: f64, n: usize) -> Vec<f64> {
    let step = (b - a) / (n - 1) as f64;
    let mut v: Vec<f64> = (0..n).map(|i| a + i as f64 * step).collect();
    v[n - 1] = b;
    v
}

/// The triangular filters [NBIN][NMEL], computed in f64 and rounded to f32 like the reference.
fn mel_filters() -> Vec<f32> {
    let fft = linspace(0.0, SR as f64 / 2.0, NBIN);
    let pts: Vec<f64> = linspace(hz_to_mel(0.0), hz_to_mel(8000.0), NMEL + 2).into_iter().map(mel_to_hz).collect();
    let mut fb = vec![0f32; NBIN * NMEL];
    for (i, f) in fft.iter().enumerate() {
        for m in 0..NMEL {
            let down = -(pts[m] - f) / (pts[m + 1] - pts[m]);
            let up = (pts[m + 2] - f) / (pts[m + 2] - pts[m + 1]);
            let v = down.min(up).max(0.0) * (2.0 / (pts[m + 2] - pts[m]));
            fb[i * NMEL + m] = v as f32;
        }
    }
    fb
}

impl Default for Mel {
    fn default() -> Self {
        Self::new()
    }
}

/// Scratch of one thread's transforms.
pub struct MelScratch {
    /// the 400 samples of the row to compute
    pub(super) frame: Vec<f32>,
    spec: Vec<num_complex::Complex<f32>>,
    scratch: Vec<num_complex::Complex<f32>>,
    power: Vec<f32>,
}

impl Mel {
    pub fn new() -> Self {
        let fft = RealFftPlanner::<f32>::new().plan_fft_forward(NFFT);
        // torch.hann_window(400): the periodic window
        let window = (0..NFFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / NFFT as f64).cos()) as f32).collect();
        let fb = mel_filters();
        let filters = (0..NMEL)
            .map(|m| {
                let col: Vec<f32> = (0..NBIN).map(|i| fb[i * NMEL + m]).collect();
                let lo = col.iter().position(|v| *v != 0.0).unwrap_or(0);
                let hi = col.iter().rposition(|v| *v != 0.0).map_or(lo, |i| i + 1);
                (lo, col[lo..hi].to_vec())
            })
            .collect();
        Mel { fft, window, filters }
    }

    pub fn scratch(&self) -> MelScratch {
        MelScratch { frame: vec![0.0; NFFT], spec: self.fft.make_output_vec(), scratch: self.fft.make_scratch_vec(), power: vec![0.0; NBIN] }
    }

    /// log10 mel of one frame of 400 samples (taken from `sc.frame`, windowed here) into `row`
    pub(super) fn frame_row(&self, sc: &mut MelScratch, row: &mut [f32]) {
        for (v, w) in sc.frame.iter_mut().zip(&self.window) {
            *v *= w;
        }
        self.fft.process_with_scratch(&mut sc.frame, &mut sc.spec, &mut sc.scratch).expect("fft");
        for (p, c) in sc.power.iter_mut().zip(&sc.spec) {
            *p = c.re * c.re + c.im * c.im;
        }
        for (o, (lo, w)) in row.iter_mut().zip(&self.filters) {
            let mut s = 0f32;
            for (p, w) in sc.power[*lo..].iter().zip(w) {
                s += p * w;
            }
            *o = s.max(1e-10).log10();
        }
    }

    /// The raw (not yet levelled) log10 mel rows `m0..m1` of a buffer in which row m covers
    /// `padded[m * 160 .. m * 160 + 400]`: a stream's buffer with the 200 reflected samples in
    /// front. Row-major [m1 - m0, 128].
    pub fn rows(&self, padded: &[f32], m0: usize, m1: usize, sc: &mut MelScratch) -> Vec<f32> {
        let mut out = vec![0f32; m1.saturating_sub(m0) * NMEL];
        for m in m0..m1 {
            sc.frame.copy_from_slice(&padded[m * HOP..m * HOP + NFFT]);
            self.frame_row(sc, &mut out[(m - m0) * NMEL..(m - m0 + 1) * NMEL]);
        }
        out
    }

    /// A whole clip: the levelled log-mel rows of the sound, [n, 128] with n = samples / 160,
    /// exactly the rows the reference keeps as valid (it pads the clip to whole seconds with
    /// zeros before the transform, which only the last rows' windows can see).
    pub fn clip(&self, wav: &[f32]) -> Mat {
        let n = wav.len() / HOP;
        let mut out = Mat::zeros(n, NMEL);
        if n == 0 {
            return out;
        }
        // the padded length the reference transforms: whole seconds, at least one
        let t = n.div_ceil(100).max(1) * 100;
        let len = wav.len().max(t * HOP) as isize;
        let at = |i: isize| -> f32 {
            // reflection at both ends of the padded signal
            let j = if i < 0 { -i } else if i >= len { 2 * (len - 1) - i } else { i };
            wav.get(j as usize).copied().unwrap_or(0.0)
        };
        let half = (NFFT / 2) as isize;
        let outm = crate::pool::SharedMut::new(&mut out.data);
        crate::pool::run_chunks(n, 32, |r0, r1| {
            let mut sc = self.scratch();
            for m in r0..r1 {
                let c = (m * HOP) as isize;
                if c - half >= 0 && c + half <= wav.len() as isize {
                    sc.frame.copy_from_slice(&wav[(c - half) as usize..(c + half) as usize]);
                } else {
                    for (j, v) in sc.frame.iter_mut().enumerate() {
                        *v = at(c - half + j as isize);
                    }
                }
                // SAFETY: row m belongs to this task alone
                let row = unsafe { outm.slice(m * NMEL, (m + 1) * NMEL) };
                self.frame_row(&mut sc, row);
            }
        });
        let peak = out.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        level(&mut out.data, peak);
        out
    }
}

/// The levelling of raw log10 rows against a peak: floor at `peak - 8`, then (x + 4) / 4.
pub fn level(rows: &mut [f32], peak: f32) {
    let floor = peak - RANGE;
    for v in rows.iter_mut() {
        *v = (v.max(floor) + 4.0) / 4.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_are_normalised_triangles() {
        let fb = mel_filters();
        // every filter is non-negative and catches at least one FFT bin (the bins are 40 Hz
        // apart, the narrowest filters 47 Hz wide)
        for m in 0..NMEL {
            let col: Vec<f32> = (0..NBIN).map(|i| fb[i * NMEL + m]).collect();
            assert!(col.iter().all(|v| *v >= 0.0));
            assert!(col.iter().any(|v| *v > 0.0), "filter {m} is empty");
        }
        // area normalisation: a triangle's area is 1, which the wide filters at the top show
        // when their weights are summed over the bins
        for m in 100..NMEL {
            let area: f32 = (0..NBIN).map(|i| fb[i * NMEL + m]).sum::<f32>() * (SR as f32 / NFFT as f32);
            assert!((area - 1.0).abs() < 0.05, "filter {m}: area {area}");
        }
    }

    #[test]
    fn a_tone_lands_in_its_bin_and_rows_match_the_stream_layout() {
        let mel = Mel::new();
        let wav: Vec<f32> = (0..SR).map(|i| (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / SR as f32).sin() * 0.5).collect();
        let x = mel.clip(&wav);
        assert_eq!((x.rows, x.cols), (100, NMEL));
        let row = x.row(50);
        let best = (0..NMEL).max_by(|a, b| row[*a].partial_cmp(&row[*b]).unwrap()).unwrap();
        // 130 points from 0 to 45.25 mel: 1 kHz (15 mel) lies between the peaks of filters 41 and 42
        assert!((41..=42).contains(&best), "1 kHz belongs to filter 41 or 42, got {best}");
        // the same rows from a buffer with the reflected head in front, levelled with the same peak
        let mut padded: Vec<f32> = wav[1..201].iter().rev().copied().collect();
        padded.extend_from_slice(&wav);
        let mut sc = mel.scratch();
        let mut rows = mel.rows(&padded, 0, 90, &mut sc);
        let raw_peak = (x.data.iter().copied().fold(f32::NEG_INFINITY, f32::max)) * 4.0 - 4.0;
        level(&mut rows, raw_peak);
        for (a, b) in rows.iter().zip(&x.data[..90 * NMEL]) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}
