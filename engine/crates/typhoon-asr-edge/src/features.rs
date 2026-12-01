//! Log-mel front end, bit-for-bit following NeMo's `FilterbankFeatures` in eval mode:
//! pre-emphasis 0.97 -> centred STFT (n_fft 512, hop 160, win 400 hann, reflect pad) ->
//! power spectrum -> mel filterbank (taken from the checkpoint) -> log(x + 2^-24) ->
//! normalisation: `per_feature` (mean / unbiased std of every bin over the utterance's frames,
//! + 1e-5 on the std; what every checkpoint of the family was trained with) or fixed global
//! per-bin statistics (`Norm::Global`, the streamable choice of a cache-aware checkpoint:
//! `per_feature` needs the whole utterance).
//!
//! `MelStream` is the same front end fed incrementally: a frame is produced as soon as the
//! samples it reads have arrived (frame t covers samples 160 t - 256 .. 160 t + 256), the
//! reflection at the end is applied by `finish`. Its frames are the frames `compute` makes.

use num_complex::Complex;
use realfft::{RealFftPlanner, RealToComplex};
use std::sync::Arc;

use crate::tensor::Mat;

/// How the log-mel frames are normalised before the encoder.
#[derive(Clone, Debug)]
pub enum Norm {
    /// per bin, mean / unbiased std over the utterance (NeMo `per_feature`)
    PerFeature,
    /// per bin, fixed `(x - mean) * inv_std`
    Global { mean: Vec<f32>, inv_std: Vec<f32> },
}

impl Norm {
    pub fn global(mean: &[f32], std: &[f32]) -> Self {
        Norm::Global { mean: mean.to_vec(), inv_std: std.iter().map(|s| 1.0 / s).collect() }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Norm::PerFeature => "per_feature",
            Norm::Global { .. } => "global",
        }
    }
}

pub struct MelExtractor {
    pub n_fft: usize,
    pub hop: usize,
    pub win_len: usize,
    pub n_mels: usize,
    pub preemph: f32,
    pub log_guard: f32,
    /// window zero-padded to n_fft (centred, like torch.stft)
    window: Vec<f32>,
    /// [n_mels, n_fft/2+1]
    fb: Vec<f32>,
    /// non-zero bin range [lo, hi) of every mel filter (they are triangular and sparse)
    fb_range: Vec<(usize, usize)>,
    fft: Arc<dyn RealToComplex<f32>>,
    /// the normalisation `compute` applies
    pub norm: Norm,
}

/// Per-task FFT scratch of one frame.
struct FrameScratch {
    frame: Vec<f32>,
    spec: Vec<Complex<f32>>,
    power: Vec<f32>,
    scratch: Vec<Complex<f32>>,
}

impl MelExtractor {
    pub fn new(n_fft: usize, hop: usize, win_len: usize, n_mels: usize, window: &[f32], fb: &[f32]) -> Self {
        assert_eq!(window.len(), win_len);
        let n_bins = n_fft / 2 + 1;
        assert_eq!(fb.len(), n_mels * n_bins, "mel filterbank shape");
        let mut w = vec![0.0f32; n_fft];
        let left = (n_fft - win_len) / 2;
        w[left..left + win_len].copy_from_slice(window);
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(n_fft);
        let mut fb_range = Vec::with_capacity(n_mels);
        for m in 0..n_mels {
            let row = &fb[m * n_bins..(m + 1) * n_bins];
            let lo = row.iter().position(|v| *v != 0.0).unwrap_or(0);
            let hi = row.iter().rposition(|v| *v != 0.0).map_or(0, |i| i + 1);
            fb_range.push((lo, hi.max(lo)));
        }
        MelExtractor {
            n_fft,
            hop,
            win_len,
            n_mels,
            preemph: 0.97,
            log_guard: 2f32.powi(-24),
            window: w,
            fb: fb.to_vec(),
            fb_range,
            fft,
            norm: Norm::PerFeature,
        }
    }

    /// Number of frames NeMo produces for `n_samples` samples (centre padding, hop 160).
    pub fn n_frames(&self, n_samples: usize) -> usize {
        n_samples / self.hop + 1
    }

    fn scratch(&self) -> FrameScratch {
        let n_bins = self.n_fft / 2 + 1;
        FrameScratch {
            frame: vec![0.0f32; self.n_fft],
            spec: vec![Complex::new(0.0, 0.0); n_bins],
            power: vec![0.0f32; n_bins],
            scratch: self.fft.make_scratch_vec(),
        }
    }

    /// One frame: `sc.frame` holds the n_fft samples (already windowed) -> unnormalised log-mel
    /// row `out` [n_mels].
    fn frame_logmel(&self, sc: &mut FrameScratch, out: &mut [f32]) {
        let n_bins = self.n_fft / 2 + 1;
        self.fft.process_with_scratch(&mut sc.frame, &mut sc.spec, &mut sc.scratch).expect("fft");
        for (p, c) in sc.power.iter_mut().zip(sc.spec.iter()) {
            *p = c.re * c.re + c.im * c.im;
        }
        #[cfg(target_os = "macos")]
        let vforce = crate::accel::available();
        #[cfg(not(target_os = "macos"))]
        let vforce = false;
        for m in 0..self.n_mels {
            let (lo, hi) = self.fb_range[m];
            let fbm = &self.fb[m * n_bins + lo..m * n_bins + hi];
            let mut s = 0.0f32;
            for (a, b) in fbm.iter().zip(sc.power[lo..hi].iter()) {
                s += a * b;
            }
            out[m] = if vforce { s + self.log_guard } else { (s + self.log_guard).ln() };
        }
        // Apple Silicon: the frame's 80 logs in one vForce call instead of 80 libm calls
        #[cfg(target_os = "macos")]
        if vforce {
            crate::accel::ln_inplace(out);
        }
    }

    /// Pre-emphasised signal: x[0] = s[0], x[i] = s[i] - 0.97 s[i-1].
    fn preemphasis(&self, samples: &[f32], prev: Option<f32>) -> Vec<f32> {
        let n = samples.len();
        let mut x = Vec::with_capacity(n);
        if n == 0 {
            return x;
        }
        x.push(match prev {
            Some(p) => samples[0] - self.preemph * p,
            None => samples[0],
        });
        for i in 1..n {
            x.push(samples[i] - self.preemph * samples[i - 1]);
        }
        x
    }

    /// Returns [T, n_mels] (time-major) log-mel features normalised with `self.norm`.
    pub fn compute(&self, samples: &[f32]) -> Mat {
        self.compute_with(samples, &self.norm)
    }

    /// `compute` with an explicit normalisation.
    pub fn compute_with(&self, samples: &[f32], norm: &Norm) -> Mat {
        let n = samples.len();
        assert!(n >= 2, "audio too short");
        let t_frames = self.n_frames(n);
        let pad = self.n_fft / 2;

        let x = self.preemphasis(samples, None);
        // reflect padding (torch semantics: no edge repeat)
        let mut padded = Vec::with_capacity(n + 2 * pad);
        for i in 0..pad {
            padded.push(x[pad - i]);
        }
        padded.extend_from_slice(&x);
        for j in 0..pad {
            padded.push(x[n - 2 - j]);
        }

        let mut feats = Mat::uninit(t_frames, self.n_mels);
        let fm = crate::pool::SharedMut::new(&mut feats.data);
        let n_mels = self.n_mels;
        // frames are independent: each task takes a contiguous range with its own FFT scratch
        crate::pool::run_chunks(t_frames, 32, |t0, t1| {
            let mut sc = self.scratch();
            let out_all = unsafe { fm.slice(t0 * n_mels, t1 * n_mels) };
            for (ti, out) in out_all.chunks_mut(n_mels).enumerate() {
                let start = (t0 + ti) * self.hop;
                for i in 0..self.n_fft {
                    sc.frame[i] = padded[start + i] * self.window[i];
                }
                self.frame_logmel(&mut sc, out);
            }
        });
        self.normalize(&mut feats, norm);
        feats
    }

    /// Normalise log-mel rows in place.
    pub fn normalize(&self, feats: &mut Mat, norm: &Norm) {
        match norm {
            Norm::PerFeature => normalize_per_feature(feats),
            Norm::Global { mean, inv_std } => normalize_global(feats, mean, inv_std),
        }
    }

    /// The front end fed incrementally (see `MelStream`).
    pub fn stream(&self) -> MelStream<'_> {
        MelStream { mel: self, x: Vec::new(), prev_sample: None, n_done: 0, finished: false, sc: self.scratch() }
    }
}

/// per-feature normalisation over time (unbiased variance, + 1e-5 on std)
pub fn normalize_per_feature(feats: &mut Mat) {
    let (t_frames, n_mels) = (feats.rows, feats.cols);
    let tf = t_frames as f32;
    for m in 0..n_mels {
        let mut mean = 0.0f32;
        for t in 0..t_frames {
            mean += feats.data[t * n_mels + m];
        }
        mean /= tf;
        let mut var = 0.0f32;
        for t in 0..t_frames {
            let d = feats.data[t * n_mels + m] - mean;
            var += d * d;
        }
        let std = (var / (tf - 1.0)).sqrt() + 1e-5;
        let inv = 1.0 / std;
        for t in 0..t_frames {
            let v = &mut feats.data[t * n_mels + m];
            *v = (*v - mean) * inv;
        }
    }
}

/// fixed per-bin statistics: (x - mean) * inv_std
pub fn normalize_global(feats: &mut Mat, mean: &[f32], inv_std: &[f32]) {
    let n_mels = feats.cols;
    assert_eq!(mean.len(), n_mels);
    assert_eq!(inv_std.len(), n_mels);
    for row in feats.data.chunks_mut(n_mels) {
        for m in 0..n_mels {
            row[m] = (row[m] - mean[m]) * inv_std[m];
        }
    }
}

/// The log-mel front end over a growing signal. `push` returns the frames that became
/// computable (those whose n_fft window lies inside the audio received so far, the first two
/// also using the start reflection), `finish` the frames at the end that read the end
/// reflection. Unnormalised rows; the caller applies `Norm::Global` (the only normalisation a
/// stream can do).
pub struct MelStream<'a> {
    mel: &'a MelExtractor,
    /// pre-emphasised samples so far
    x: Vec<f32>,
    prev_sample: Option<f32>,
    /// frames produced so far
    n_done: usize,
    finished: bool,
    sc: FrameScratch,
}

impl<'a> MelStream<'a> {
    /// samples received so far
    pub fn n_samples(&self) -> usize {
        self.x.len()
    }

    /// frames produced so far
    pub fn n_frames(&self) -> usize {
        self.n_done
    }

    /// x at a (possibly negative or past-the-end) index with torch's reflect padding
    #[inline]
    fn at(&self, i: isize) -> f32 {
        let n = self.x.len() as isize;
        let j = if i < 0 { -i } else if i >= n { 2 * (n - 1) - i } else { i };
        self.x[j as usize]
    }

    fn frame(&mut self, t: usize, out: &mut [f32]) {
        let mel = self.mel;
        let pad = (mel.n_fft / 2) as isize;
        let start = (t * mel.hop) as isize - pad;
        for i in 0..mel.n_fft {
            self.sc.frame[i] = self.at(start + i as isize) * mel.window[i];
        }
        mel.frame_logmel(&mut self.sc, out);
    }

    /// Append samples; returns the newly computable frames [k, n_mels] (k may be 0).
    pub fn push(&mut self, samples: &[f32]) -> Mat {
        assert!(!self.finished, "MelStream::push after finish");
        if samples.is_empty() {
            return Mat::zeros(0, self.mel.n_mels);
        }
        let x = self.mel.preemphasis(samples, self.prev_sample);
        self.prev_sample = Some(samples[samples.len() - 1]);
        self.x.extend_from_slice(&x);
        let n = self.x.len();
        let pad = self.mel.n_fft / 2;
        // frame t reads x[hop t - pad .. hop t + pad): computable once hop t + pad <= n; frame 0's
        // start reflection reads x[1 ..= pad], so it also needs n >= pad + 1
        if n < pad + 1 {
            return Mat::zeros(0, self.mel.n_mels);
        }
        let t_avail = (n - pad) / self.mel.hop + 1;
        let k = t_avail.saturating_sub(self.n_done);
        let mut out = Mat::uninit(k, self.mel.n_mels);
        for i in 0..k {
            let t = self.n_done + i;
            let mut row = vec![0.0f32; self.mel.n_mels];
            self.frame(t, &mut row);
            out.row_mut(i).copy_from_slice(&row);
        }
        self.n_done += k;
        out
    }

    /// The end of the signal: the remaining frames (they read the end reflection).
    pub fn finish(&mut self) -> Mat {
        assert!(!self.finished, "MelStream::finish twice");
        self.finished = true;
        let n = self.x.len();
        if n < 2 {
            return Mat::zeros(0, self.mel.n_mels);
        }
        let total = self.mel.n_frames(n);
        let k = total.saturating_sub(self.n_done);
        let mut out = Mat::uninit(k, self.mel.n_mels);
        for i in 0..k {
            let t = self.n_done + i;
            let mut row = vec![0.0f32; self.mel.n_mels];
            self.frame(t, &mut row);
            out.row_mut(i).copy_from_slice(&row);
        }
        self.n_done += k;
        out
    }
}
