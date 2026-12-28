//! PoopeyASR models in the server (the engine's other model family, `typhoon_asr::poopey`).
//!
//! A model directory with a PoopeyASR `config.json` is loaded beside the FastConformer models and
//! answers the same endpoints under its name:
//!
//! * `POST /v1/transcribe`, `POST /v1/audio/transcriptions`: the recording is read as the model's
//!   reference package reads it (cut at pauses into pieces of at most 30 s). The answer has the
//!   text, the model's `syllables` (`{start, end, text}`, seconds) and `timestamps.word` (runs of
//!   syllables: a word of English, or Thai up to a pause or two seconds).
//! * `keywords` are the words of the model's own word boost (a beam search over its character
//!   places that prefers them where it heard something close), each character worth
//!   `boost_score` (default 2.0, natural log probability). This is another mechanism than the
//!   keyword boosting of the hybrid FastConformer models: there are no spoken forms and no
//!   thresholds, and a word with characters the model never writes (digits) is left out and
//!   named in `keywords_left_out`. `keywords` of the answer lists the boost words found in the
//!   text with their times and, as `score`, the bonus each one carried.
//! * `GET /v1/stream`: the model's own stream (640 ms chunks, `PoopeyStream`) on a thread of the
//!   session, one stream per segment of the server's pause detection. `partial` carries the text
//!   so far: the syllables that are final, then the newest ones on their first reading
//!   (`settled`: the number of leading characters that no longer change); `final` the segment's
//!   text with its syllables.

use anyhow::Result;
use axum::{body::Bytes, http::StatusCode};
use serde_json::json;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::{mpsc, oneshot};
use typhoon_asr::poopey::{boost::SCORE, round2, PoopeyModel, Syllable, WordBoost};

use crate::stream::Cmd;
use crate::{AppState, JobInput, Timings, Work, Word};

const SR: usize = 16000;
/// compiled boost lists kept per model
const BOOST_CACHE_MAX: usize = 256;
/// a stream that has written nothing after this much sound starts afresh (so that silence does
/// not pile up frames), keeping the last `RESTART_KEEP_S`
const SILENT_RESTART_S: f64 = 20.0;
const RESTART_KEEP_S: f64 = 1.0;
/// a syllable's span this much longer than a spoken syllable holds a pause that opens a new word
const SYLLABLE_S: f64 = 0.35;
const WORD_PAUSE_S: f64 = 0.48;
const WORD_MAX_S: f64 = 2.0;

pub(crate) struct Loaded {
    pub(crate) name: String,
    pub(crate) model: Arc<PoopeyModel>,
    /// boost lists by (the request's text, loose, score)
    boosts: Mutex<HashMap<(String, bool, u64), Arc<WordBoost>>>,
}

impl Loaded {
    pub(crate) fn load(name: String, dir: &Path) -> Result<Self> {
        let t = Instant::now();
        let model = Arc::new(PoopeyModel::load(dir)?);
        eprintln!(
            "model `{name}` loaded from {} in {:.0} ms, backend {}, PoopeyASR, {:.1}M parameters",
            dir.display(),
            t.elapsed().as_secs_f64() * 1000.0,
            model.backend(),
            model.n_params() as f64 / 1e6
        );
        Ok(Loaded { name, model, boosts: Mutex::new(HashMap::new()) })
    }

    /// what `/v1/models` says about the model
    pub(crate) fn info(&self) -> serde_json::Value {
        let c = &self.model.cfg;
        json!({
            "family": "poopeyasr", "decoder": "ctc", "heads": ["ctc"],
            "params_m": (self.model.n_params() as f64 / 1e5).round() / 10.0,
            "d_model": c.db, "n_layers": c.lf + c.lb + c.lc, "vocab_size": c.nch + 1,
            // `keywords` are taken: the model's word boost
            "keyword_boosting": true, "word_boost": true,
            "streaming": {"chunk_s": c.chunk_ms as f64 / 1000.0, "kind": "chunked"},
        })
    }
}

/// The boost words of a request from its `keywords` / `boost_score` fields (`None` without a
/// list). Errors are what the client did wrong (400).
pub(crate) fn boost_of(m: &Loaded, keywords: Option<&str>, score: Option<&str>, loose: bool) -> Result<Option<Arc<WordBoost>>, String> {
    let Some(text) = keywords.map(str::trim).filter(|s| !s.is_empty()) else { return Ok(None) };
    let score = match score.map(str::trim).filter(|s| !s.is_empty()) {
        None => SCORE,
        Some(t) => {
            let v: f64 = t.parse().map_err(|_| format!("boost_score must be a number, got {t:?}"))?;
            if !v.is_finite() || !(0.0..=20.0).contains(&v) {
                return Err("boost_score is the bonus of a boost word for each of its characters, in natural log probability: 0 to 20 (default 2)".into());
            }
            v
        }
    };
    let key = (text.to_string(), loose, score.to_bits());
    if let Some(b) = m.boosts.lock().unwrap().get(&key) {
        return Ok(Some(b.clone()));
    }
    let list = crate::parse_keywords(text, loose)?;
    if list.len() > crate::MAX_KEYWORDS {
        return Err(format!("{} boost words; at most {} per request", list.len(), crate::MAX_KEYWORDS));
    }
    if let Some(e) = list.iter().find(|e| e.text.chars().count() > crate::MAX_KEYWORD_CHARS) {
        return Err(format!("keyword \"{}\" is longer than {} characters", e.text, crate::MAX_KEYWORD_CHARS));
    }
    let words: Vec<String> = list.into_iter().map(|e| e.text).collect();
    let b = m.model.word_boost(&words, score);
    let mut cache = m.boosts.lock().unwrap();
    if cache.len() >= BOOST_CACHE_MAX {
        cache.clear();
    }
    cache.insert(key, b.clone());
    Ok(Some(b))
}

/// A syllable's start for a reader: from the speech, not from the pause before it.
fn shown(s: &Syllable) -> f64 {
    if s.end - s.start - SYLLABLE_S >= 0.3 {
        s.end - SYLLABLE_S
    } else {
        s.start
    }
}

/// Syllables -> runs a subtitle can show: a new run at a space (English words), at a pause, or
/// when the run is two seconds long (Thai is written without spaces).
pub(crate) fn words(syllables: &[Syllable]) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    let mut open = false;
    for s in syllables {
        let pause = s.end - s.start - SYLLABLE_S >= WORD_PAUSE_S;
        let too_long = out.last().is_some_and(|w| s.end - w.start >= WORD_MAX_S);
        if !open || pause || too_long || s.text.starts_with(' ') {
            out.push(Word { text: String::new(), start: round2(shown(s)), end: s.end });
        }
        let w = out.last_mut().expect("pushed above");
        w.text.push_str(&s.text);
        w.end = s.end;
        open = !s.text.ends_with(' ');
    }
    for w in out.iter_mut() {
        w.text = w.text.trim().to_string();
    }
    out.retain(|w| !w.text.is_empty());
    out
}

/// The boost words that stand in the text, each with the time of the syllables it covers and,
/// as `score`, the bonus the search gave it (its boost score times its characters).
fn found(boost: &WordBoost, syllables: &[Syllable]) -> Vec<serde_json::Value> {
    let text: String = syllables.iter().map(|s| s.text.as_str()).collect();
    // byte offset where each syllable starts
    let mut starts = Vec::with_capacity(syllables.len());
    let mut n = 0;
    for s in syllables {
        starts.push(n);
        n += s.text.len();
    }
    let mut hits = Vec::new();
    for (w, bonus) in boost.words.iter().zip(&boost.bonus) {
        for (at, _) in text.match_indices(w.as_str()) {
            let first = starts.partition_point(|s| *s <= at).saturating_sub(1);
            let last = starts.partition_point(|s| *s < at + w.len()).saturating_sub(1);
            hits.push((at, json!({"text": w, "start_s": round2(shown(&syllables[first])), "end_s": syllables[last].end, "score": bonus})));
        }
    }
    hits.sort_by_key(|h| h.0);
    hits.into_iter().map(|h| h.1).collect()
}

/// The answer to one request.
pub(crate) struct Answer {
    text: String,
    model: String,
    audio_seconds: f64,
    syllables: Vec<Syllable>,
    timing: Timings,
    /// with boost words: those found in the text, and those the model cannot write
    keywords: Option<(Vec<serde_json::Value>, Vec<String>)>,
}

impl Answer {
    fn n_chars(&self) -> usize {
        self.text.chars().count()
    }

    fn with_keywords(&self, v: &mut serde_json::Value) {
        if let Some((hits, left_out)) = &self.keywords {
            v["keywords"] = json!(hits);
            if !left_out.is_empty() {
                v["keywords_left_out"] = json!(left_out);
            }
        }
    }

    /// the shape of `POST /v1/transcribe`
    pub(crate) fn native(&self) -> serde_json::Value {
        let mut v = json!({
            "text": self.text, "model": self.model, "audio_seconds": self.audio_seconds, "n_tokens": self.n_chars(),
            "timing_ms": self.timing, "syllables": self.syllables, "timestamps": {"word": words(&self.syllables)},
        });
        self.with_keywords(&mut v);
        v
    }

    /// the shape of `POST /v1/audio/transcriptions`
    pub(crate) fn openai(&self) -> serde_json::Value {
        // usage in both shapes, as for the other models: input = frames of 80 ms, output = characters
        let input_tokens = (self.audio_seconds * 12.5).round() as u64;
        let mut v = json!({
            "text": self.text, "model": self.model,
            "usage": {"type": "duration", "seconds": self.audio_seconds.round() as u64,
                      "input_tokens": input_tokens, "output_tokens": self.n_chars(), "total_tokens": input_tokens + self.n_chars() as u64},
            "timing_ms": self.timing,
            "timestamps": {"word": words(&self.syllables), "syllable": self.syllables},
        });
        self.with_keywords(&mut v);
        v
    }
}

fn run(m: &Loaded, input: &JobInput, boost: Option<&Arc<WordBoost>>, enqueued: Instant) -> Result<Answer, String> {
    let t0 = Instant::now();
    let queue_ms = (t0 - enqueued).as_secs_f64() * 1000.0;
    let samples = crate::input_samples(input)?;
    let wav_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let tr = m.model.recognize(&samples, boost).map_err(|e| e.to_string())?;
    Ok(Answer {
        keywords: boost.map(|b| (found(b, &tr.syllables), b.left_out.iter().map(|(w, _)| w.clone()).collect())),
        text: tr.text,
        model: m.name.clone(),
        audio_seconds: samples.len() as f64 / SR as f64,
        syllables: tr.syllables,
        timing: Timings {
            queue: queue_ms,
            decode_wav: wav_ms,
            features: tr.timing.feat_ms,
            encoder: tr.timing.enc_ms,
            decoder: tr.timing.dec_ms,
            keywords: 0.0,
            total: queue_ms + t0.elapsed().as_secs_f64() * 1000.0,
        },
    })
}

/// One transcription through the worker pool (the same queue and workers as the other models).
pub(crate) async fn submit(state: &AppState, m: Arc<Loaded>, audio: Bytes, keywords: Option<&str>, score: Option<&str>, loose: bool) -> Result<Answer, (StatusCode, String)> {
    let boost = boost_of(&m, keywords, score, loose).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let input = crate::request_input(state, audio).await?;
    let (tx, rx) = oneshot::channel();
    let _inflight = crate::Inflight::new(state);
    let enqueued = Instant::now();
    let task = Box::new(move || {
        let _ = tx.send(run(&m, &input, boost.as_ref(), enqueued));
    });
    if state.tx.send(Work::Task(task)).is_err() {
        return Err((StatusCode::SERVICE_UNAVAILABLE, "workers gone".into()));
    }
    match rx.await {
        Ok(Ok(r)) => {
            state.served.fetch_add(1, Ordering::Relaxed);
            Ok(r)
        }
        Ok(Err(e)) => Err((StatusCode::BAD_REQUEST, e)),
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, "worker dropped".into())),
    }
}

/// One warm-up request for a worker (a second of a tone), before the server listens.
pub(crate) fn warm_up(tx: &crossbeam_channel::Sender<Work>, m: Arc<Loaded>, wav: Bytes) -> oneshot::Receiver<Result<crate::TranscribeResponse, String>> {
    let (rt, rr) = oneshot::channel();
    let task = Box::new(move || {
        let _ = run(&m, &JobInput::Wav(wav), None, Instant::now());
        drop(rt); // the waiting side only waits for this to be over
    });
    tx.send(Work::Task(task)).expect("the workers are up");
    rr
}

/// The engine side of a PoopeyASR stream: every packet goes through the model's own stream as it
/// arrives; the server's pause detection ends a segment, and the next one starts a new stream.
pub(crate) fn stream_thread(m: Arc<Loaded>, boost: Option<Arc<WordBoost>>, mut rx: mpsc::Receiver<Cmd>, tx: mpsc::UnboundedSender<serde_json::Value>) {
    let model = &*m.model;
    let new_stream = || {
        let s = model.stream().with_pending(true);
        match &boost {
            Some(b) => s.with_boost(b.clone()),
            None => s,
        }
    };
    let mut ses = new_stream();
    let mut seg_idx = 0usize;
    // where the open stream began, and how much sound the session has taken
    let mut seg_start_s = 0.0f64;
    let mut audio_s = 0.0f64;
    let mut compute_ms = 0.0f64;
    let mut shown = String::new();
    // the last second of sound, for a stream that starts afresh in silence
    let keep = (RESTART_KEEP_S * SR as f64) as usize;
    let mut tail: Vec<f32> = Vec::new();
    while let Some(cmd) = rx.blocking_recv() {
        match cmd {
            Cmd::Audio(s) => {
                audio_s += s.len() as f64 / SR as f64;
                let t0 = Instant::now();
                let read = ses.feed(&s);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                compute_ms += ms;
                tail.extend_from_slice(&s);
                if tail.len() > 2 * keep {
                    tail.drain(..tail.len() - keep);
                }
                if read == 0 {
                    continue;
                }
                let r = ses.result();
                let settled: usize = r.syllables[..r.settled].iter().map(|s| s.text.chars().count()).sum();
                let mut text = r.text;
                for p in ses.pending() {
                    text.push_str(&p.text);
                }
                if text != shown {
                    let _ = tx.send(json!({
                        "type": "partial", "segment": seg_idx, "text": text, "stable": false, "settled": settled,
                        "start_s": seg_start_s, "end_s": audio_s, "decode_ms": ms, "step": ses.reads,
                    }));
                    shown = text;
                } else if shown.is_empty() && ses.audio_s() >= SILENT_RESTART_S {
                    // nothing heard for a long time: a new stream over the last second
                    let from = tail.len().saturating_sub(keep);
                    ses = new_stream();
                    ses.feed(&tail[from..]);
                    seg_start_s = audio_s - (tail.len() - from) as f64 / SR as f64;
                }
            }
            Cmd::Cut { emit } | Cmd::End { emit } => {
                let t0 = Instant::now();
                ses.finish();
                let r = ses.result_tidied();
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                compute_ms += ms;
                if emit {
                    let syllables: Vec<Syllable> = r.syllables.iter().map(|s| Syllable { start: round2(s.start + seg_start_s), end: round2(s.end + seg_start_s), text: s.text.clone() }).collect();
                    let mut ev = json!({
                        "type": "final", "segment": seg_idx, "text": r.text, "start_s": seg_start_s, "end_s": audio_s,
                        "decode_ms": ms, "compute_ms": compute_ms, "steps": ses.reads, "n_tokens": r.text.chars().count(),
                        "syllables": syllables,
                    });
                    if let Some(b) = &boost {
                        ev["keywords"] = json!(found(b, &syllables));
                    }
                    eprintln!("stream {} seg {} final {:.1}-{:.1}s {} chunks, {:.0} ms compute, last {:.1} ms, {} chars", m.name, seg_idx, seg_start_s, audio_s, ses.reads, compute_ms, ms, r.text.chars().count());
                    let _ = tx.send(ev);
                }
                seg_idx += 1;
                seg_start_s = audio_s;
                compute_ms = 0.0;
                shown.clear();
                tail.clear();
                if matches!(cmd, Cmd::End { .. }) {
                    break;
                }
                ses = new_stream();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn syl(start: f64, end: f64, text: &str) -> Syllable {
        Syllable { start, end, text: text.to_string() }
    }

    #[test]
    fn syllables_become_runs_for_subtitles() {
        let s = [syl(0.0, 0.3, "that "), syl(0.3, 0.5, "is "), syl(0.5, 0.7, "ne"), syl(0.7, 0.9, "ver "), syl(0.9, 2.1, "วัน"), syl(2.1, 2.3, "หยุด")];
        let w = words(&s);
        let got: Vec<(&str, f64, f64)> = w.iter().map(|w| (w.text.as_str(), w.start, w.end)).collect();
        // "วัน" comes after a pause: its run starts with the speech, 0.35 s before its end
        assert_eq!(got, vec![("that", 0.0, 0.3), ("is", 0.3, 0.5), ("never", 0.5, 0.9), ("วันหยุด", 1.75, 2.3)]);
    }

    #[test]
    fn boost_words_in_the_text_get_their_times() {
        let chars: Vec<String> = ["<blank>", "<unk>", " ", "a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let b = WordBoost::from_list(&["bc a", "cc"], 2.0, &chars);
        let s = [syl(0.0, 0.2, "ab"), syl(0.2, 0.4, "c "), syl(0.4, 0.6, "ab")];
        assert_eq!(found(&b, &s), vec![json!({"text": "bc a", "start_s": 0.0, "end_s": 0.6, "score": 8.0})]);
    }
}
