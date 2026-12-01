//! A streaming transcription session over a cache-aware checkpoint: audio comes in as
//! it is recorded, text comes out chunk by chunk and never changes.
//!
//! Per step the session takes the next chunk of log-mel frames (49 on the first step, 56 =
//! 7 encoder frames afterwards for the [70, 6] checkpoint), prepends the last 9 frames of the
//! previous chunk for the causal subsampling, runs the encoder with its per-layer caches
//! (`ConformerEncoder::forward_stream`), and decodes the chunk's 7 encoder frames with the
//! greedy transducer carried across chunks (`TransducerDecoder::stream_step`). The chunk grid is
//! anchored at the first frame and is the grid the attention mask was trained on, so the stream's
//! encoder frames are those of the offline `forward` with the chunk mask; the text is the
//! offline greedy text.
//!
//! The front end is `MelStream` with the checkpoint's fixed global normalisation (per-utterance
//! `per_feature` cannot be computed before the utterance ends). `finish` flushes the last
//! partial chunk; the encoder frames of the whole stream are kept so the CTC head can run over
//! them at the end for keyword boosting (`finish_boosted`).

use anyhow::{anyhow, Result};
use std::time::Instant;

use crate::decoder::StreamDecoder;
use crate::encoder::LayerCache;
use crate::features::{MelStream, Norm};
use crate::model::{Boost, Head, Model, StreamCfg, Timing, Transcript};
use crate::tensor::Mat;

/// A token the stream produced.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Emitted {
    pub token: usize,
    /// absolute encoder frame of the emission
    pub frame: usize,
    pub duration: usize,
    /// the step (chunk) that produced it, from 0
    pub step: usize,
    /// seconds of audio the session had received when it came out
    pub audio_s: f64,
}

/// Timing of one step.
#[derive(Debug, Clone, serde::Serialize)]
pub struct StepStat {
    pub step: usize,
    /// feature frames in the chunk (without the cache frames)
    pub feat_frames: usize,
    pub enc_frames: usize,
    pub audio_s: f64,
    pub feat_ms: f64,
    pub enc_ms: f64,
    pub dec_ms: f64,
    pub n_emitted: usize,
}

pub struct StreamSession<'m> {
    m: &'m Model,
    pub cfg: StreamCfg,
    norm: Norm,
    mel: MelStream<'m>,
    /// feature rows not yet consumed (normalised)
    pending: Vec<f32>,
    n_mels: usize,
    /// the last `cfg.feat_cache` feature rows fed to the encoder
    feat_cache: Vec<f32>,
    caches: Vec<LayerCache>,
    dec: StreamDecoder,
    /// every encoder frame so far [n, d] (for the CTC head at the end)
    enc_all: Mat,
    steps: usize,
    audio_s: f64,
    feat_ms_pending: f64,
    pub stats: Vec<StepStat>,
    finished: bool,
    t_start: Instant,
    /// the final text of a segment: the stream's greedy tokens (false) or the model's own decode
    /// over every encoder frame of the segment - patch decoding when the model has it on (true);
    /// the partials never change either way, only the final may differ from the last partial
    pub polish: bool,
}

impl<'m> StreamSession<'m> {
    /// A session over `m` (must be a cache-aware streaming checkpoint with global statistics).
    pub fn new(m: &'m Model) -> Result<Self> {
        let cfg = m.stream_cfg().ok_or_else(|| anyhow!("not a cache-aware streaming checkpoint (chunked-limited attention with causal convolutions): an offline checkpoint streams by re-decoding (the server's WebSocket)"))?;
        let norm = m.global_norm().ok_or_else(|| anyhow!("streaming needs the checkpoint's global log-mel statistics (preprocessor.global_stats): per-utterance normalisation cannot be streamed"))?;
        Ok(StreamSession {
            m,
            cfg,
            norm,
            mel: m.mel.stream(),
            pending: Vec::new(),
            n_mels: m.mel.n_mels,
            feat_cache: Vec::new(),
            caches: m.encoder.new_caches(),
            dec: m.decoder.stream_new(),
            enc_all: Mat::zeros(0, m.encoder.d_model),
            steps: 0,
            audio_s: 0.0,
            feat_ms_pending: 0.0,
            stats: Vec::new(),
            finished: false,
            t_start: Instant::now(),
            polish: false,
        })
    }

    /// Same, with the final decode set (`polish`, see the field).
    pub fn with_polish(m: &'m Model, polish: bool) -> Result<Self> {
        let mut s = Self::new(m)?;
        s.polish = polish;
        Ok(s)
    }

    /// feature frames the next step needs
    fn need(&self) -> usize {
        if self.steps == 0 { self.cfg.first_chunk_feat } else { self.cfg.chunk_feat }
    }

    /// Feed samples (16 kHz mono); returns the tokens the completed chunks produced.
    pub fn push(&mut self, samples: &[f32]) -> Vec<Emitted> {
        assert!(!self.finished, "push after finish");
        let t0 = Instant::now();
        let mut rows = self.mel.push(samples);
        self.m.mel.normalize(&mut rows, &self.norm);
        self.pending.extend_from_slice(&rows.data);
        self.audio_s += samples.len() as f64 / self.m.cfg.sample_rate as f64;
        self.feat_ms_pending += t0.elapsed().as_secs_f64() * 1000.0;
        let mut out = Vec::new();
        while self.pending.len() / self.n_mels >= self.need() {
            let n = self.need();
            out.extend(self.step(n));
        }
        out
    }

    /// The end of the audio: the remaining frames go through as the last (partial) chunk.
    pub fn finish(&mut self) -> Vec<Emitted> {
        assert!(!self.finished, "finish twice");
        let t0 = Instant::now();
        let mut rows = self.mel.finish();
        self.m.mel.normalize(&mut rows, &self.norm);
        self.pending.extend_from_slice(&rows.data);
        self.feat_ms_pending += t0.elapsed().as_secs_f64() * 1000.0;
        let mut out = Vec::new();
        // whole chunks first (the frame grid must not move), then whatever is left
        while self.pending.len() / self.n_mels >= self.need() {
            let n = self.need();
            out.extend(self.step(n));
        }
        let rest = self.pending.len() / self.n_mels;
        if rest > 0 {
            out.extend(self.step(rest));
        }
        self.finished = true;
        out
    }

    /// One encoder + decoder step over the next `n` pending feature rows.
    fn step(&mut self, n: usize) -> Vec<Emitted> {
        let nm = self.n_mels;
        let chunk: Vec<f32> = self.pending.drain(..n * nm).collect();
        // input = cache frames (none on the first step) ++ chunk
        let mut data = Vec::with_capacity(self.feat_cache.len() + chunk.len());
        data.extend_from_slice(&self.feat_cache);
        data.extend_from_slice(&chunk);
        let feats = Mat::from_vec(data.len() / nm, nm, data);
        let drop = if self.steps == 0 { 0 } else { self.cfg.drop };
        let t1 = Instant::now();
        let enc = self.m.encoder.forward_stream(&feats, drop, &mut self.caches);
        let t2 = Instant::now();
        let n_before = self.dec.out.tokens.len();
        self.m.decoder.stream_step(&mut self.dec, &enc);
        let t3 = Instant::now();
        let step = self.steps;
        let out: Vec<Emitted> = (n_before..self.dec.out.tokens.len())
            .map(|i| Emitted {
                token: self.dec.out.tokens[i],
                frame: self.dec.out.frames[i],
                duration: self.dec.out.durations.get(i).copied().unwrap_or(0),
                step,
                audio_s: self.audio_s,
            })
            .collect();
        self.stats.push(StepStat {
            step,
            feat_frames: n,
            enc_frames: enc.rows,
            audio_s: self.audio_s,
            feat_ms: self.feat_ms_pending,
            enc_ms: (t2 - t1).as_secs_f64() * 1000.0,
            dec_ms: (t3 - t2).as_secs_f64() * 1000.0,
            n_emitted: out.len(),
        });
        self.feat_ms_pending = 0.0;
        self.enc_all.data.extend_from_slice(&enc.data);
        self.enc_all.rows += enc.rows;
        // the subsampling cache: the last feat_cache rows of this chunk
        let keep = self.cfg.feat_cache.min(n);
        self.feat_cache = chunk[(n - keep) * nm..].to_vec();
        self.steps += 1;
        out
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    pub fn audio_s(&self) -> f64 {
        self.audio_s
    }

    /// The tokens so far.
    pub fn decoded(&self) -> &crate::decoder::Decoded {
        &self.dec.out
    }

    /// The text so far.
    pub fn text(&self) -> String {
        self.m.tokenizer.decode(&self.dec.out.tokens)
    }

    /// encoder frames so far
    pub fn n_enc_frames(&self) -> usize {
        self.enc_all.rows
    }

    /// After `finish`: the transcript of the whole stream, with keyword boosting over the CTC
    /// head on all its encoder frames when `boost` is given (the final text of the utterance,
    /// like `Model::transcribe_boosted`).
    pub fn transcript(&self, boost: Option<Boost>) -> Result<Transcript> {
        assert!(self.finished, "transcript before finish");
        let t0 = Instant::now();
        // the final decode: the stream's own tokens, or (polish) the model's decode of the whole
        // segment - patch decoding, when it is on, judges local alternatives with both heads
        let (dec, patches, patch_stats) = if self.polish && (self.m.patch.is_some() || self.m.beam.is_some()) && self.enc_all.rows > 0 {
            self.m.decode_full(&self.enc_all, Head::Transducer)?
        } else {
            (self.dec.out.clone(), Vec::new(), None)
        };
        let polish_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (text, keywords) = match boost {
            Some(b) => self.m.boost(&self.enc_all, &dec, Head::Transducer, b)?,
            None => (self.m.tokenizer.decode(&dec.tokens), Vec::new()),
        };
        let kws_ms = t0.elapsed().as_secs_f64() * 1000.0 - polish_ms;
        let feat_ms: f64 = self.stats.iter().map(|s| s.feat_ms).sum();
        let enc_ms: f64 = self.stats.iter().map(|s| s.enc_ms).sum();
        let dec_ms: f64 = self.stats.iter().map(|s| s.dec_ms).sum::<f64>() + polish_ms;
        Ok(Transcript {
            text,
            head: Head::Transducer,
            tokens: dec.tokens,
            frames: dec.frames,
            durations: dec.durations,
            n_mel_frames: self.mel.n_frames(),
            n_enc_frames: self.enc_all.rows,
            timing: Timing { feat_ms, enc_ms, dec_ms, kws_ms, total_ms: feat_ms + enc_ms + dec_ms + kws_ms },
            keywords,
            patches,
            patch_stats,
        })
    }

    /// wall time since the session was created
    pub fn elapsed_s(&self) -> f64 {
        self.t_start.elapsed().as_secs_f64()
    }
}
