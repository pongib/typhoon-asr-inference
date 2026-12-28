//! HTTP transcription server.
//!
//!   typhoon-asr-server --model typhoon-asr-realtime=/models/typhoon-asr-realtime \
//!                           --model typhoon-isan-asr-realtime=/models/typhoon-isan-asr-realtime --workers 8
//!   typhoon-asr-server --models-dir /models --workers 8      (every model directory under /models)
//!
//!   POST /v1/transcribe[?model=NAME]   body: 16 kHz mono PCM16 wav (Content-Type audio/wav or octet-stream)
//!                                      or multipart/form-data with `file` (+ optional `model`) fields;
//!                                      any other audio container / sample rate is converted with ffmpeg
//!   POST /v1/audio/transcriptions      OpenAI-compatible: multipart `file` + `model` -> {"text": ...}
//!   GET  /v1/stream?model=NAME&key=…   WebSocket streaming (see stream.rs)
//!
//!   Keyword boosting (models with a CTC head, i.e. hybrid TDT + CTC checkpoints): `keywords` as a query parameter
//!   or form field — a JSON array of strings or entries separated by commas / newlines — and an
//!   optional `tau` (minimum per-piece mean log-prob of a spot, default -4). An entry is the text to
//!   write, or `text = spoken | spoken` when it is said differently from how it is written (the
//!   spoken forms are aligned, the text is spliced in: `Linux = ลินุกซ์ | ลีนุกซ์`); in a JSON
//!   array an entry may also be `{"text": …, "spoken": [...], "tau": …}` with a threshold of its
//!   own. The transcript is the transducer decode with every accepted spot spliced in; the answer
//!   lists the hits (`keywords: [{text, spoken?, start_s, end_s, score}]`) and the time spent
//!   (`timing_ms.keywords`). On the OpenAI-shaped endpoint the `prompt` field is read as a plain
//!   list when `keywords` is absent (split on commas, newlines and spaces; ignored for a model
//!   without a CTC head).
//!   GET  /v1/models                    the loaded models (+ per model: rnnt/tdt, heads, size)
//!   POST /v1/session                   (master key) -> short-lived token a browser may use as `key`
//!   GET  /healthz                      {status, workers, models, served, inflight}; 503 once draining
//!   GET  /livez                        200 while the process is up (liveness probe; /healthz is the readiness one)
//!   GET  /metrics                      Prometheus text: asr_inflight (queue depth, the autoscaling signal), asr_served_total,
//!                                      asr_stream_sessions (open streaming sessions)
//!
//! SIGTERM / ctrl-c: /healthz turns 503 at once and the server goes on as before for `--drain-delay`
//! seconds (a Service has time to drop the pod): requests are answered - each with
//! `Connection: close`, so that keep-alive clients move to a new connection - streaming sessions
//! run and new ones are opened. Then the listener closes, the requests in flight are finished, and every
//! streaming session is ended - the final of its open segment, then `done` with
//! `"reason":"shutdown"` - so that its client connects again, by then to an instance that stays;
//! `--drain-streams` is how long a session that is still finishing is waited for.
//!
//! One request = one worker thread running the engine single-threaded (rayon pool of 1);
//! `--workers` requests run concurrently, every worker can serve every model. AMX tile state is
//! per thread, so workers never contend.
//!
//! `--batch N`: a worker that finds requests waiting takes its share of them (queue length /
//! workers, at most N - 1) along with its own and runs those of one model through the engine
//! together (`Model::transcribe_batch`): the weights are read once for the batch, each answer is
//! the one the request would get alone. Requests only wait while every worker is busy, so below
//! saturation nothing changes; as a backlog builds the batches grow and the server answers more
//! requests per second.

use anyhow::{anyhow, Result};
use axum::{
    body::Bytes,
    extract::{DefaultBodyLimit, FromRequest, Multipart, Query, State},
    http::{header, StatusCode},
    routing::{get, post},
    Json, Router,
};
use clap::Parser;
use serde::Serialize;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::io::AsyncWriteExt;
use tokio::sync::oneshot;
use tower_http::cors::{Any, CorsLayer};
use typhoon_asr::{parse_list, Boost, Entry, Hit, Keyword, Model};

mod poopey;
mod stream;

// every allocation of 1 KB or more on a cache-line boundary (see `aligned`)
#[global_allocator]
static GLOBAL: typhoon_asr::aligned::AlignedAlloc = typhoon_asr::aligned::AlignedAlloc;


#[derive(Parser)]
struct Args {
    /// model directory, or NAME=DIR; repeatable, the first one is the default
    #[arg(long = "model")]
    models: Vec<String>,
    /// load every sub-directory of DIR that contains config.json + model.safetensors (name = directory
    /// name, sorted; the first one is the default) — what the container image uses, so one image can
    /// carry any set of models
    #[arg(long)]
    models_dir: Option<PathBuf>,
    /// the model a request without `model` gets and the one `/v1/models` reports as default
    /// (default: the first one loaded) — e.g. `typhoon-asr-realtime` when `--models-dir` sorts another model before it
    #[arg(long)]
    default_model: Option<String>,
    #[arg(long, default_value_t = 8)]
    workers: usize,
    #[arg(long, default_value = "0.0.0.0")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// require `Authorization: Bearer <key>` (or `?key=`) on the API (env TYPHOON_API_KEY also works)
    #[arg(long, env = "TYPHOON_API_KEY")]
    api_key: Option<String>,
    /// lifetime in seconds of the tokens minted by POST /v1/session
    #[arg(long, default_value_t = 900)]
    session_ttl: u64,
    /// ffmpeg binary used to convert input that is not 16 kHz PCM wav
    #[arg(long, default_value = "ffmpeg")]
    ffmpeg: String,
    /// decode up to N concurrent requests of the same model together in one worker (one pass over
    /// the decoder weights per step for the batch; results identical to N = 0). Off by default:
    /// with one worker per vCPU the parallel single decoders beat the serialised batch.
    #[arg(long, default_value_t = 0)]
    batch_decode: usize,
    /// a worker that finds requests waiting takes its share of them, up to N, and runs those of the
    /// same model through the engine together: the encoder and decoder weights are read once for
    /// the batch instead of once per request, every transcript is the one the request would get
    /// alone (with patch or beam decoding the encoder pass is shared and each utterance is decoded
    /// on its own). Requests only wait while every worker is busy, so nothing changes below
    /// saturation. 1 = off.
    #[arg(long, default_value_t = 1)]
    batch: usize,
    /// audio (seconds) one batch may hold; a longer request runs alone
    #[arg(long, default_value_t = 30.0)]
    batch_seconds: f64,
    /// keyword pipeline of the hybrid model: `verified` (aliases, verifier, transplant;
    /// needs tokenizer.json next to the model) or `card` (the model card's tau-splice)
    #[arg(long, default_value = "verified")]
    kws_pipeline: String,
    /// transducer decode: adaptive beam `N[,margin[,ctc_weight[,prune[,dur_margin]]]]` (`6` = the
    /// preset: about −0.3 CER for ~+1.5 ms of decoder work per request);
    /// absent = greedy
    #[arg(long)]
    beam: Option<String>,
    /// transducer decode of hybrid checkpoints: patch decoding (the default) - greedy with
    /// local alternatives judged by both heads; `off` = plain greedy, a spec
    /// `margin[,dur_margin[,prune[,horizon[,max_alts[,ctc_weight[,theta]]]]]]` sets its parameters
    #[arg(long, num_args = 0..=1, default_missing_value = "1")]
    patch: Option<String>,
    /// hybrid checkpoints: fall back to the CTC greedy decode when the transducer decode loops
    #[arg(long)]
    loop_guard: bool,
    /// serve this directory at /samples/ (the demo page lists `index.json` of it, see
    /// engine/tools/make_demo_samples.py)
    #[arg(long)]
    samples: Option<PathBuf>,
    /// seconds to keep serving after SIGTERM / ctrl-c while /healthz already answers 503, before
    /// the listener closes and the requests still in flight are finished — a pod being taken out
    /// of a Service drains instead of cutting connections (0 = stop accepting at once,
    /// negative = exit on the signal with the requests in flight cut)
    #[arg(long, default_value_t = 0.0, allow_hyphen_values = true)]
    drain_delay: f64,
    /// attention context `L,R` (encoder frames, -1 = unlimited) for the streaming checkpoints that
    /// were trained with several (e.g. `70,6` = 0.48 s of look-ahead instead of a default of
    /// `130,12` = 0.96 s); models trained with one context are not affected
    #[arg(long, allow_hyphen_values = true)]
    att_context: Option<String>,
    /// the arithmetic of the linear layers, for every model of this server: `auto` (by CPU: bf16
    /// with AMX, else f32), `f32`, or `int8` (8-bit weights and activations on a CPU with VNNI:
    /// faster, the results no longer the model's to float precision)
    #[arg(long)]
    precision: Option<String>,
    /// seconds a streaming session may go without any message from its client before the server
    /// ends it as if the client had said end: the open segment gets its final, `done` carries
    /// `"reason":"idle"` and the socket is closed (0 = never)
    #[arg(long, default_value_t = 60.0)]
    stream_idle_timeout: f64,
    /// seconds of audio a streaming session may hold that are not decoded yet; past it the server
    /// stops reading the session's socket until the engine has caught up, so a client that sends
    /// faster than the engine decodes is slowed down instead of filling memory
    #[arg(long, default_value_t = 30.0)]
    stream_backlog: f64,
    /// the longest audio one request may carry, in seconds (0 = no limit); a longer one is
    /// answered with 413 (a second of slack is allowed: a "five-minute" file is rarely exactly
    /// that once its container has padded it). The encoder attends over the whole utterance, so time and memory grow
    /// faster than the audio: on one Emerald Rapids core the 115M model takes 28 s for five
    /// minutes of audio and two minutes for ten, and a 30-minute file held a worker for more than
    /// ten minutes with over 2 GB to itself - two of them had a 4 GiB pod killed. Longer
    /// recordings are for the client to split, or for /v1/stream, which segments at pauses
    #[arg(long, default_value_t = 300.0)]
    max_audio: f64,
    /// seconds to wait, once the listener is closed and the requests in flight are answered, for
    /// the streaming sessions to finish: when the drain delay is over each of them is ended with
    /// the final of its open segment and `done`, and a decode that is still running then gets
    /// this long (0 = exit at once, which cuts what is not finished)
    #[arg(long, default_value_t = 10.0)]
    drain_streams: f64,
}

#[derive(Serialize)]
pub(crate) struct TranscribeResponse {
    pub(crate) text: String,
    pub(crate) model: String,
    pub(crate) audio_seconds: f64,
    pub(crate) n_tokens: usize,
    pub(crate) timing_ms: Timings,
    /// the keywords spotted and spliced in; present only when the request carried a list
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) keywords: Option<Vec<Hit>>,
    /// word-level timestamps of the plain decode (sentencepiece word boundaries, a new word after a
    /// pause of more than 0.48 s); sent only when the request asks for `include_timestamps`
    #[serde(skip)]
    pub(crate) words: Vec<Word>,
}

#[derive(Serialize, Clone, Debug)]
pub(crate) struct Word {
    pub(crate) text: String,
    pub(crate) start: f64,
    pub(crate) end: f64,
}

/// tokens + emission frames (80 ms) -> words: a piece starting with `▁`, a gap of more than 6 frames
/// (0.48 s) or a word already 2 s long opens a new word (Thai is written without spaces, so a "word"
/// here is a subtitle-sized run of pieces); a word ends one frame after its last token
pub(crate) fn words(tokens: &[usize], frames: &[usize], pieces: &[String]) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    let mut prev: Option<usize> = None;
    for (&id, &fr) in tokens.iter().zip(frames.iter()) {
        let piece = pieces.get(id).map(String::as_str).unwrap_or("");
        let too_long = out.last().map_or(false, |w| fr as f64 * 0.08 - w.start >= 2.0);
        let boundary = piece.starts_with('\u{2581}') || too_long || prev.map_or(true, |pf| fr.saturating_sub(pf) > 6);
        let text = piece.trim_start_matches('\u{2581}');
        let start = (fr as f64 * 8.0).round() / 100.0;
        let end = ((fr + 1) as f64 * 8.0).round() / 100.0;
        match out.last_mut() {
            Some(w) if !boundary => { w.text.push_str(text); w.end = end; }
            _ => out.push(Word { text: text.to_string(), start, end }),
        }
        prev = Some(fr);
    }
    out.retain(|w| !w.text.is_empty());
    out
}

#[derive(Serialize)]
pub(crate) struct Timings {
    pub(crate) queue: f64,
    pub(crate) decode_wav: f64,
    pub(crate) features: f64,
    pub(crate) encoder: f64,
    pub(crate) decoder: f64,
    /// CTC log-probs + keyword alignment + splice (0 without a list)
    pub(crate) keywords: f64,
    pub(crate) total: f64,
}

/// a request's keyword list, compiled once (shared by every decode of a streaming session)
#[derive(Clone)]
pub(crate) struct JobBoost {
    pub(crate) keywords: Arc<Vec<Keyword>>,
    pub(crate) tau: Option<f32>,
    /// the raw entries for the verified pipeline; `None` = the card recipe
    pub(crate) entries: Option<Arc<Vec<Entry>>>,
}

impl JobBoost {
    pub(crate) fn as_boost(&self) -> Boost<'_> {
        Boost { keywords: &self.keywords, tau: self.tau, entries: self.entries.as_deref().map(|v| v.as_slice()) }
    }
}

const MAX_KEYWORDS: usize = 2000;
const MAX_KEYWORD_CHARS: usize = 200;

/// A keyword list as a request carries it: a JSON array of strings, or entries separated by
/// commas and newlines (`loose`: spaces too, for the OpenAI `prompt` field). Entries are trimmed,
/// empty ones dropped, duplicates removed (first occurrence kept).
pub(crate) fn parse_keywords(text: &str, loose: bool) -> Result<Vec<Entry>, String> {
    parse_list(text, loose)
}

/// compiled lists kept by (model, the request's text, loose): a deployment tends to send the same
/// list on every request, and parsing + compiling 500 entries costs as much as spotting them
const KW_CACHE_MAX: usize = 256;

fn kws_debug() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_KWS_DEBUG").is_ok())
}

/// The boost of a request from its `keywords` / `tau` fields (`None` when it has no list).
/// Errors are what the client did wrong (400).
pub(crate) fn make_boost(state: &AppState, model: &LoadedModel, keywords: Option<&str>, tau: Option<&str>, loose: bool) -> Result<Option<JobBoost>, String> {
    let Some(text) = keywords.map(str::trim).filter(|s| !s.is_empty()) else { return Ok(None) };
    if model.model.spotter.is_none() {
        return Err(format!("model `{}` has no CTC head: keyword boosting needs a hybrid checkpoint (TDT + CTC)", model.name));
    }
    let tau = match tau.map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some(t) => {
            let v: f32 = t.parse().map_err(|_| format!("tau must be a number, got {t:?}"))?;
            if !v.is_finite() || v > 0.0 {
                return Err("tau is a log-prob threshold: a finite number <= 0 (default -4; lower = more spots)".into());
            }
            Some(v)
        }
    };
    let key = (model.name.clone(), text.to_string(), loose);
    let verified = state.kws_pipeline == "verified" && model.model.booster.is_some();
    if let Some((k, e)) = state.kw_cache.lock().unwrap().get(&key) {
        return Ok(Some(JobBoost { keywords: k.clone(), tau, entries: verified.then(|| e.clone()) }));
    }
    let t0 = Instant::now();
    let list = parse_keywords(text, loose)?;
    let n_forms: usize = list.iter().map(|e| 1 + e.spoken.len()).sum();
    if n_forms > MAX_KEYWORDS {
        return Err(format!("{n_forms} keyword forms; at most {MAX_KEYWORDS} per request"));
    }
    if let Some(k) = list.iter().flat_map(|e| e.forms()).find(|k| k.chars().count() > MAX_KEYWORD_CHARS) {
        return Err(format!("keyword \"{k}\" is longer than {MAX_KEYWORD_CHARS} characters"));
    }
    if let Some(e) = list.iter().find(|e| e.tau.map_or(false, |t| !t.is_finite() || t > 0.0)) {
        return Err(format!("keyword \"{}\": tau is a log-prob threshold, a finite number <= 0", e.text));
    }
    let kws = Arc::new(model.model.compile_entries(&list).map_err(|e| e.to_string())?);
    if kws_debug() {
        eprintln!("keywords: {} entries ({} compiled) parsed and compiled in {:.2} ms", list.len(), kws.len(), t0.elapsed().as_secs_f64() * 1e3);
    }
    let entries = Arc::new(list);
    let mut cache = state.kw_cache.lock().unwrap();
    if cache.len() >= KW_CACHE_MAX {
        cache.clear();
    }
    cache.insert(key, (kws.clone(), entries.clone()));
    Ok(Some(JobBoost { keywords: kws, tau, entries: verified.then_some(entries) }))
}

pub(crate) enum JobInput {
    Wav(Bytes),
    Samples(Vec<f32>),
}

pub(crate) struct Job {
    pub(crate) input: JobInput,
    pub(crate) model: Arc<LoadedModel>,
    pub(crate) boost: Option<JobBoost>,
    pub(crate) enqueued: Instant,
    pub(crate) reply: oneshot::Sender<Result<TranscribeResponse, String>>,
}

/// What a worker takes from the queue: a request for a FastConformer model, or a piece of work
/// that brings its own code (a request for a PoopeyASR model, see `poopey`). Both wait in the
/// same queue for the same workers.
pub(crate) enum Work {
    Job(Job),
    Task(Box<dyn FnOnce() + Send>),
}

pub(crate) struct LoadedModel {
    pub(crate) name: String,
    pub(crate) model: Arc<Model>,
    /// batched TDT decoder shared by this model's requests (None = decode inside the worker)
    pub(crate) batcher: Option<Batcher>,
}

/// Batched TDT decoding across concurrent requests of one model without an extra thread: a
/// worker that has an encoder output pushes it to the queue; if no worker is currently decoding,
/// it becomes the *leader* and runs `batch_step` over everything queued (admitting arrivals
/// between steps) until every utterance in its batch is done, then hands over. The others block
/// on their reply channel meanwhile. Per utterance the result is identical to decoding alone.
pub(crate) struct Batcher {
    state: Mutex<BatcherState>,
    max_batch: usize,
}

struct BatcherState {
    queue: Vec<BatchSlot>,
    leader: bool,
}

struct BatchSlot {
    item: typhoon_asr::decoder::BatchItem,
    reply: crossbeam_channel::Sender<(typhoon_asr::Decoded, f64)>,
    started: Instant,
}

impl Batcher {
    fn new(max_batch: usize) -> Self {
        Batcher { state: Mutex::new(BatcherState { queue: Vec::new(), leader: false }), max_batch }
    }

    /// Decode `enc` through the shared batch; returns (decoded, decoder ms).
    fn decode(&self, model: &Model, enc: typhoon_asr::tensor::Mat) -> (typhoon_asr::Decoded, f64) {
        use typhoon_asr::decoder::BatchItem;
        let item = model.decoder.batch_new(&enc);
        let (tx, rx) = crossbeam_channel::bounded(1);
        let mut st = self.state.lock().unwrap();
        st.queue.push(BatchSlot { item, reply: tx, started: Instant::now() });
        if st.leader {
            drop(st);
            return rx.recv().unwrap_or_else(|_| (typhoon_asr::Decoded::default(), 0.0));
        }
        st.leader = true;
        let mut active: Vec<BatchSlot> = Vec::new();
        loop {
            // admit what is waiting (up to max_batch in flight)
            let room = self.max_batch.saturating_sub(active.len());
            let take = st.queue.len().min(room);
            active.extend(st.queue.drain(..take));
            if active.is_empty() {
                st.leader = false;
                break;
            }
            drop(st);
            {
                let mut refs: Vec<&mut BatchItem> = active.iter_mut().map(|s| &mut s.item).collect();
                model.decoder.batch_step(&mut refs);
            }
            let mut i = 0;
            while i < active.len() {
                if active[i].item.done() {
                    let slot = active.swap_remove(i);
                    let ms = slot.started.elapsed().as_secs_f64() * 1000.0;
                    let _ = slot.reply.send((slot.item.out, ms));
                } else {
                    i += 1;
                }
            }
            st = self.state.lock().unwrap();
        }
        drop(st);
        rx.recv().unwrap_or_else(|_| (typhoon_asr::Decoded::default(), 0.0))
    }
}

pub(crate) struct AppState {
    pub(crate) tx: crossbeam_channel::Sender<Work>,
    /// the FastConformer models
    pub(crate) models: Vec<Arc<LoadedModel>>,
    /// the PoopeyASR models (the other model family, see `poopey`)
    pub(crate) poopey: Vec<Arc<poopey::Loaded>>,
    /// the model a request without `model` gets
    pub(crate) default_model: String,
    pub(crate) workers: usize,
    pub(crate) batch: usize,
    pub(crate) served: AtomicU64,
    pub(crate) inflight: AtomicU64,
    /// streaming sessions open right now
    pub(crate) streams: AtomicU64,
    /// what a streaming session may take (`--stream-idle-timeout`, `--stream-backlog`)
    pub(crate) stream: stream::StreamLimits,
    /// seconds of audio one request may carry (0 = no limit)
    max_audio_s: f64,
    /// set by the shutdown signal: /healthz answers 503 from then on (readiness fails, the Service drops the pod)
    pub(crate) draining: AtomicBool,
    /// turns true when the drain delay after the shutdown signal is over: every streaming session
    /// ends itself then
    pub(crate) stop: tokio::sync::watch::Sender<bool>,
    pub(crate) api_key: Option<String>,
    pub(crate) sessions: Mutex<HashMap<String, Instant>>,
    pub(crate) session_ttl: Duration,
    pub(crate) ffmpeg: String,
    /// compiled keyword lists by (model, request text, loose) — see `make_boost`
    pub(crate) kw_cache: Mutex<HashMap<(String, String, bool), (Arc<Vec<Keyword>>, Arc<Vec<Entry>>)>>,
    /// keyword pipeline of the hybrid model: `verified` (when the model has its booster) or `card`
    pub(crate) kws_pipeline: String,
}

impl AppState {
    /// the FastConformer model called `name`, or the default one when `name` is empty (a request
    /// for a PoopeyASR model is taken by `poopey_model` before this is asked)
    pub(crate) fn model(&self, name: Option<&str>) -> Result<Arc<LoadedModel>, String> {
        let n = name.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(&self.default_model);
        self.models.iter().find(|m| m.name == n).cloned().ok_or_else(|| format!("unknown model `{n}`; loaded: {}", self.model_names().join(", ")))
    }

    /// the PoopeyASR model called `name` (the default model when `name` is empty), if it is one
    pub(crate) fn poopey_model(&self, name: Option<&str>) -> Option<Arc<poopey::Loaded>> {
        if self.poopey.is_empty() {
            return None;
        }
        let n = name.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(&self.default_model);
        self.poopey.iter().find(|m| m.name == n).cloned()
    }

    /// every loaded model, the default first
    pub(crate) fn model_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.models.iter().map(|m| m.name.clone()).chain(self.poopey.iter().map(|m| m.name.clone())).collect();
        if let Some(i) = v.iter().position(|n| *n == self.default_model) {
            let d = v.remove(i);
            v.insert(0, d);
        }
        v
    }

    /// `key` is the master key or a live session token
    pub(crate) fn key_ok(&self, key: Option<&str>) -> bool {
        let Some(master) = &self.api_key else { return true };
        let Some(k) = key.map(str::trim).filter(|s| !s.is_empty()) else { return false };
        if k == master {
            return true;
        }
        let mut s = self.sessions.lock().unwrap();
        let now = Instant::now();
        s.retain(|_, exp| *exp > now);
        s.contains_key(k)
    }

    pub(crate) fn new_session(&self) -> String {
        let token: String = rand::random::<[u8; 24]>().iter().map(|b| format!("{b:02x}")).collect();
        self.sessions.lock().unwrap().insert(token.clone(), Instant::now() + self.session_ttl);
        token
    }
}

const INDEX_HTML: &str = include_str!("index.html");

async fn index() -> axum::response::Html<&'static str> {
    axum::response::Html(INDEX_HTML)
}

fn bearer(headers: &header::HeaderMap) -> Option<&str> {
    headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim)
}

fn authorized(state: &AppState, headers: &header::HeaderMap, query: &HashMap<String, String>) -> bool {
    state.key_ok(bearer(headers)) || state.key_ok(query.get("key").map(String::as_str))
}

fn unauthorized() -> (StatusCode, Json<serde_json::Value>) {
    (StatusCode::UNAUTHORIZED, Json(serde_json::json!({"error": "missing or wrong API key (Authorization: Bearer … or ?key=…)"})))
}

/// Plain RIFF/WAVE PCM16 parsed without hound's per-sample iterator (same arithmetic, ~10x faster);
/// None = not a plain PCM16 wav, let the general path decide.
fn decode_wav_fast(b: &[u8]) -> Option<Result<Vec<f32>, String>> {
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return None;
    }
    let (mut pos, mut fmt, mut data) = (12usize, None, None);
    while pos + 8 <= b.len() {
        let id = &b[pos..pos + 4];
        let sz = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().ok()?) as usize;
        let body = pos + 8;
        if id == b"fmt " {
            if sz < 16 || body + 16 > b.len() {
                return None;
            }
            let u16le = |o: usize| u16::from_le_bytes([b[body + o], b[body + o + 1]]);
            let sr = u32::from_le_bytes(b[body + 4..body + 8].try_into().ok()?);
            fmt = Some((u16le(0), u16le(2) as usize, sr, u16le(14)));
        } else if id == b"data" {
            data = Some(&b[body..(body + sz).min(b.len())]);
            break;
        }
        pos = body + sz + (sz & 1);
    }
    let (tag, ch, sr, bits) = fmt?;
    let data = data?;
    if tag != 1 || bits != 16 || ch == 0 {
        return None;
    }
    if sr != 16000 {
        return Some(Err(format!("sample rate {sr} != 16000")));
    }
    let n = data.len() / (2 * ch);
    let mut out = Vec::with_capacity(n);
    if ch == 1 {
        for s in data[..n * 2].chunks_exact(2) {
            out.push(i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0);
        }
    } else {
        for frame in data[..n * 2 * ch].chunks_exact(2 * ch) {
            let mut acc = 0.0f32;
            for s in frame.chunks_exact(2) {
                acc += i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0;
            }
            out.push(acc / ch as f32);
        }
    }
    if out.len() < 1600 {
        return Some(Err("audio shorter than 0.1 s".into()));
    }
    Some(Ok(out))
}

/// Ok(samples) if `bytes` is a wav we can use directly, Err(reason) otherwise
fn decode_wav(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if let Some(r) = decode_wav_fast(bytes) {
        return r;
    }
    let mut r = hound::WavReader::new(Cursor::new(bytes)).map_err(|e| format!("bad wav: {e}"))?;
    let spec = r.spec();
    if spec.sample_rate != 16000 {
        return Err(format!("sample rate {} != 16000", spec.sample_rate));
    }
    let ch = spec.channels as usize;
    let mut out = Vec::with_capacity(r.len() as usize / ch);
    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => {
            let mut acc = 0.0f32;
            let mut n = 0;
            for s in r.samples::<i16>() {
                acc += s.map_err(|e| e.to_string())? as f32 / 32768.0;
                n += 1;
                if n == ch {
                    out.push(acc / ch as f32);
                    acc = 0.0;
                    n = 0;
                }
            }
        }
        (hound::SampleFormat::Float, 32) => {
            let mut acc = 0.0f32;
            let mut n = 0;
            for s in r.samples::<f32>() {
                acc += s.map_err(|e| e.to_string())?;
                n += 1;
                if n == ch {
                    out.push(acc / ch as f32);
                    acc = 0.0;
                    n = 0;
                }
            }
        }
        (f, b) => return Err(format!("unsupported wav format {f:?}/{b}")),
    }
    if out.len() < 1600 {
        return Err("audio shorter than 0.1 s".into());
    }
    Ok(out)
}

/// anything the browser or a client may upload (mp3, m4a, webm/opus, 44.1 kHz wav, …) -> 16 kHz mono
/// samples. Raw s16le on the pipe: a wav written to a pipe has no valid chunk sizes. With a limit
/// (`max_s` > 0) ffmpeg stops shortly past it: enough to see that the audio is too long, without
/// holding hours of decoded samples of a small compressed file.
async fn to_samples16k(ffmpeg: &str, input: Bytes, max_s: f64) -> Result<Vec<f32>> {
    let stop = (max_s > 0.0).then(|| ["-t".to_string(), format!("{:.3}", max_s + 2.0 * AUDIO_SLACK_S)]);
    let mut child = tokio::process::Command::new(ffmpeg)
        .args(["-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", "16000"])
        .args(stop.iter().flatten())
        .args(["-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| anyhow!("cannot run {ffmpeg}: {e}"))?;
    let mut stdin = child.stdin.take().unwrap();
    let writer = tokio::spawn(async move {
        let _ = stdin.write_all(&input).await;
        let _ = stdin.shutdown().await;
    });
    let out = child.wait_with_output().await?;
    let _ = writer.await;
    if !out.status.success() || out.stdout.len() < 3200 {
        return Err(anyhow!("ffmpeg could not decode the audio: {}", String::from_utf8_lossy(&out.stderr).trim()));
    }
    Ok(out.stdout.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect())
}

/// the samples of a job, or why it cannot run
fn job_samples(job: &Job) -> Result<Vec<f32>, String> {
    input_samples(&job.input)
}

pub(crate) fn input_samples(input: &JobInput) -> Result<Vec<f32>, String> {
    match input {
        JobInput::Wav(b) => decode_wav(b),
        JobInput::Samples(s) => if s.len() < 1600 { Err("audio shorter than 0.1 s".into()) } else { Ok(s.clone()) },
    }
}

fn respond(job: &Job, samples: &[f32], tr: typhoon_asr::Transcript, queue_ms: f64, decode_wav_ms: f64, picked: Instant) -> TranscribeResponse {
    let words = words(&tr.tokens, &tr.frames, &job.model.model.tokenizer.pieces);
    TranscribeResponse {
        words,
        text: tr.text,
        model: job.model.name.clone(),
        audio_seconds: samples.len() as f64 / 16000.0,
        n_tokens: tr.tokens.len(),
        timing_ms: Timings {
            queue: queue_ms,
            decode_wav: decode_wav_ms,
            features: tr.timing.feat_ms,
            encoder: tr.timing.enc_ms,
            decoder: tr.timing.dec_ms,
            keywords: tr.timing.kws_ms,
            total: queue_ms + picked.elapsed().as_secs_f64() * 1000.0,
        },
        keywords: job.boost.as_ref().map(|_| tr.keywords),
    }
}

fn run_one(job: Job) {
    let t0 = Instant::now();
    let queue_ms = (t0 - job.enqueued).as_secs_f64() * 1000.0;
    let res = match job_samples(&job) {
        Err(e) => Err(e),
        Ok(samples) => {
            let t1 = Instant::now();
            let tr = match (&job.model.batcher, &job.boost) {
                (Some(b), None) => {
                    // encoder here, decoder through the shared batch (one weight pass per step)
                    let (enc, feat_ms, enc_ms) = job.model.model.encode(&samples);
                    let n_enc = enc.rows;
                    let (dec, dec_ms) = b.decode(&job.model.model, enc);
                    Ok(typhoon_asr::Transcript {
                        text: job.model.model.tokenizer.decode(&dec.tokens),
                        head: typhoon_asr::Head::Transducer,
                        tokens: dec.tokens,
                        frames: dec.frames,
                        durations: dec.durations,
                        n_mel_frames: 0,
                        n_enc_frames: n_enc,
                        timing: typhoon_asr::Timing { feat_ms, enc_ms, dec_ms, kws_ms: 0.0, total_ms: feat_ms + enc_ms + dec_ms },
                        keywords: Vec::new(),
                        patches: Vec::new(),
                        patch_stats: None,
                    })
                }
                (_, boost) => job.model.model.transcribe_boosted(&samples, boost.as_ref().map(|b| b.as_boost())),
            };
            match tr {
                Err(e) => Err(e.to_string()),
                Ok(tr) => Ok(respond(&job, &samples, tr, queue_ms, (t1 - t0).as_secs_f64() * 1000.0, t0)),
            }
        }
    };
    let _ = job.reply.send(res);
}

/// Several requests taken by one worker: those of the same model go through the engine together
/// (`Model::transcribe_batch`), at most `max_seconds` of audio per batch, in arrival order.
fn run_many(jobs: Vec<Job>, max_seconds: f64) {
    let picked = Instant::now();
    // (job, samples, queue ms, wav decode ms) of the requests that can run
    let mut ready: Vec<(Job, Vec<f32>, f64, f64)> = Vec::with_capacity(jobs.len());
    for job in jobs {
        let t = Instant::now();
        let queue_ms = (picked - job.enqueued).as_secs_f64() * 1000.0;
        match job_samples(&job) {
            Err(e) => {
                let _ = job.reply.send(Err(e));
            }
            Ok(samples) => ready.push((job, samples, queue_ms, t.elapsed().as_secs_f64() * 1000.0)),
        }
    }
    while !ready.is_empty() {
        // the first waiting request and what may ride with it: same model, within the audio budget
        let model = ready[0].0.model.clone();
        let mut secs = 0.0;
        let mut take = Vec::new();
        for (i, (job, samples, _, _)) in ready.iter().enumerate() {
            let s = samples.len() as f64 / 16000.0;
            if Arc::ptr_eq(&job.model, &model) && (take.is_empty() || secs + s <= max_seconds) {
                take.push(i);
                secs += s;
            }
        }
        let mut group = Vec::with_capacity(take.len());
        for &i in take.iter().rev() {
            group.push(ready.remove(i));
        }
        group.reverse();
        let refs: Vec<&[f32]> = group.iter().map(|g| g.1.as_slice()).collect();
        let boosts: Vec<Option<Boost>> = group.iter().map(|g| g.0.boost.as_ref().map(|b| b.as_boost())).collect();
        match model.model.transcribe_batch_boosted(&refs, &boosts) {
            Err(e) => {
                let e = e.to_string();
                for (job, _, _, _) in group {
                    let _ = job.reply.send(Err(e.clone()));
                }
            }
            Ok(trs) => {
                for ((job, samples, queue_ms, wav_ms), tr) in group.into_iter().zip(trs) {
                    let r = respond(&job, &samples, tr, queue_ms, wav_ms, picked);
                    let _ = job.reply.send(Ok(r));
                }
            }
        }
    }
}

/// `TYPHOON_BATCH_GREEDY=1`: a free worker takes everything that waits (up to the batch size)
/// instead of its share - the policy the fair one was measured against
fn batch_greedy() -> bool {
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| std::env::var("TYPHOON_BATCH_GREEDY").is_ok())
}

fn worker_loop(rx: crossbeam_channel::Receiver<Work>, workers: usize, max_batch: usize, max_seconds: f64) {
    while let Ok(work) = rx.recv() {
        let job = match work {
            Work::Job(job) => job,
            Work::Task(task) => {
                task();
                continue;
            }
        };
        if max_batch <= 1 || job.model.batcher.is_some() {
            run_one(job);
            continue;
        }
        // Nothing waits while a worker is free, so requests are only waiting when every worker is
        // busy. This worker takes its share of them: with q waiting and W workers, q / W ride
        // along (the other workers will take theirs as they finish). A short queue is then served
        // one by one as before - joining a batch would make a request slower than the next free
        // worker - and the batches grow to the limit only as the backlog does.
        let want = if batch_greedy() { max_batch } else { (1 + rx.len() / workers.max(1)).min(max_batch) };
        let mut jobs = vec![job];
        // a task met on the way runs after the batch, on its own
        let mut tasks = Vec::new();
        while jobs.len() < want {
            match rx.try_recv() {
                Ok(Work::Job(j)) => jobs.push(j),
                Ok(Work::Task(t)) => tasks.push(t),
                Err(_) => break,
            }
        }
        if jobs.len() == 1 {
            run_one(jobs.pop().unwrap());
        } else {
            run_many(jobs, max_seconds);
        }
        for task in tasks {
            task();
        }
    }
}

/// A request's audio as a job takes it (converted with ffmpeg when it is not 16 kHz PCM wav), or
/// 413 when it is longer than the server allows.
pub(crate) async fn request_input(state: &AppState, audio: Bytes) -> Result<JobInput, (StatusCode, String)> {
    let limit = state.max_audio_s;
    let (input, samples) = match decode_wav(&audio) {
        Ok(s) => (JobInput::Wav(audio), s.len()),
        Err(_) => {
            let s = to_samples16k(&state.ffmpeg, audio, limit).await.map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
            let n = s.len();
            (JobInput::Samples(s), n)
        }
    };
    if limit > 0.0 && samples as f64 > (limit + AUDIO_SLACK_S) * 16000.0 {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("the audio is longer than {limit:.0} s, the most one request may carry: send it in segments, or stream it over /v1/stream"),
        ));
    }
    Ok(input)
}

/// A request in flight, counted in `AppState::inflight` until this is dropped — also when the
/// client goes away mid-request and the handler is dropped (aborted load-test requests
/// used to leave `inflight` raised for good)
pub(crate) struct Inflight<'a>(&'a AtomicU64);

impl<'a> Inflight<'a> {
    pub(crate) fn new(state: &'a AppState) -> Self {
        state.inflight.fetch_add(1, Ordering::Relaxed);
        Inflight(&state.inflight)
    }
}

impl Drop for Inflight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

/// run one transcription; converts the input with ffmpeg when it is not 16 kHz PCM wav
async fn submit(state: &AppState, model: Arc<LoadedModel>, audio: Bytes, boost: Option<JobBoost>) -> Result<TranscribeResponse, (StatusCode, String)> {
    let input = request_input(state, audio).await?;
    let (tx, rx) = oneshot::channel();
    let _inflight = Inflight::new(state);
    if state.tx.send(Work::Job(Job { input, model, boost, enqueued: Instant::now(), reply: tx })).is_err() {
        return Err((StatusCode::SERVICE_UNAVAILABLE, "workers gone".into()));
    }
    let res = rx.await;
    match res {
        Ok(Ok(r)) => {
            state.served.fetch_add(1, Ordering::Relaxed);
            Ok(r)
        }
        Ok(Err(e)) => Err((StatusCode::BAD_REQUEST, e)),
        Err(_) => Err((StatusCode::INTERNAL_SERVER_ERROR, "worker dropped".into())),
    }
}

/// bytes of one request body
const MAX_BODY: usize = 64 << 20;
/// seconds a request's audio may be over `--max-audio` before it is refused
const AUDIO_SLACK_S: f64 = 1.0;

/// What went wrong while a body was read: 413 when it was over `MAX_BODY`, 400 otherwise.
fn body_error(e: String) -> (StatusCode, String) {
    if e.contains("length limit") {
        (StatusCode::PAYLOAD_TOO_LARGE, format!("the request body is larger than {} MiB", MAX_BODY >> 20))
    } else {
        (StatusCode::BAD_REQUEST, e)
    }
}

fn err_json(e: (StatusCode, String)) -> (StatusCode, Json<serde_json::Value>) {
    (e.0, Json(serde_json::json!({"error": e.1, "detail": e.1})))
}

/// the fields of a multipart request
#[derive(Default)]
struct Form {
    audio: Option<Bytes>,
    model: Option<String>,
    keywords: Option<String>,
    tau: Option<String>,
    /// PoopeyASR models: the bonus of a boost word for each of its characters
    boost_score: Option<String>,
    /// OpenAI's free-text hint, read as a keyword list when `keywords` is absent
    prompt: Option<String>,
    /// "true" -> the response carries `timestamps: {word: [{text, start, end}]}` (what an API
    /// gateway in front of the server builds srt / vtt / verbose_json from)
    include_timestamps: Option<String>,
}

fn truthy(v: Option<&str>) -> bool {
    matches!(v.map(|x| x.trim().to_ascii_lowercase()).as_deref(), Some("true") | Some("1") | Some("yes"))
}

async fn read_multipart(mut mp: Multipart) -> Result<Form, String> {
    let mut f = Form::default();
    while let Some(field) = mp.next_field().await.map_err(|e| e.to_string())? {
        match field.name() {
            Some("file") | Some("audio") => f.audio = Some(field.bytes().await.map_err(|e| e.to_string())?),
            Some("model") => f.model = Some(field.text().await.map_err(|e| e.to_string())?),
            Some("keywords") => f.keywords = Some(field.text().await.map_err(|e| e.to_string())?),
            Some("tau") => f.tau = Some(field.text().await.map_err(|e| e.to_string())?),
            Some("boost_score") => f.boost_score = Some(field.text().await.map_err(|e| e.to_string())?),
            Some("prompt") => f.prompt = Some(field.text().await.map_err(|e| e.to_string())?),
            Some("include_timestamps") => f.include_timestamps = Some(field.text().await.map_err(|e| e.to_string())?),
            _ => {}
        }
    }
    if f.audio.is_none() {
        return Err("no `file` field".into());
    }
    Ok(f)
}

async fn transcribe(
    State(state): State<Arc<AppState>>,
    Query(q): Query<HashMap<String, String>>,
    headers: header::HeaderMap,
    req: axum::extract::Request,
) -> (StatusCode, Json<serde_json::Value>) {
    if !authorized(&state, &headers, &q) {
        return unauthorized();
    }
    let ct = headers.get(header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
    let form = if ct.starts_with("multipart/form-data") {
        match Multipart::from_request(req, &state).await {
            Ok(mp) => match read_multipart(mp).await {
                Ok(x) => x,
                Err(e) => return err_json(body_error(e)),
            },
            Err(e) => return err_json(body_error(e.to_string())),
        }
    } else {
        match axum::body::to_bytes(req.into_body(), MAX_BODY).await {
            Ok(b) => Form { audio: Some(b), ..Form::default() },
            Err(e) => return err_json(body_error(e.to_string())),
        }
    };
    let audio = form.audio.unwrap_or_default();
    // form fields first, query parameters otherwise
    let keywords = form.keywords.as_deref().or(q.get("keywords").map(String::as_str));
    if let Some(m) = state.poopey_model(form.model.as_deref().or(q.get("model").map(String::as_str))) {
        let score = form.boost_score.as_deref().or(q.get("boost_score").map(String::as_str));
        return match poopey::submit(&state, m, audio, keywords, score, false).await {
            Ok(r) => (StatusCode::OK, Json(r.native())),
            Err(e) => err_json(e),
        };
    }
    let model = match state.model(form.model.as_deref().or(q.get("model").map(String::as_str))) {
        Ok(m) => m,
        Err(e) => return err_json((StatusCode::NOT_FOUND, e)),
    };
    let tau = form.tau.as_deref().or(q.get("tau").map(String::as_str));
    let boost = match make_boost(&state, &model, keywords, tau, false) {
        Ok(b) => b,
        Err(e) => return err_json((StatusCode::BAD_REQUEST, e)),
    };
    let want_ts = truthy(form.include_timestamps.as_deref().or(q.get("include_timestamps").map(String::as_str)));
    match submit(&state, model, audio, boost).await {
        Ok(r) => {
            let mut v = serde_json::to_value(&r).unwrap();
            if want_ts {
                v["timestamps"] = serde_json::json!({"word": r.words});
            }
            (StatusCode::OK, Json(v))
        }
        Err(e) => err_json(e),
    }
}

/// OpenAI `audio/transcriptions` shape, so an OpenAI client with `baseURL` pointed here just works
async fn openai_transcriptions(
    State(state): State<Arc<AppState>>,
    Query(q): Query<HashMap<String, String>>,
    headers: header::HeaderMap,
    mp: Multipart,
) -> (StatusCode, Json<serde_json::Value>) {
    if !authorized(&state, &headers, &q) {
        return unauthorized();
    }
    let form = match read_multipart(mp).await {
        Ok(x) => x,
        Err(e) => return err_json(body_error(e)),
    };
    let audio = form.audio.unwrap_or_default();
    let want_ts = truthy(form.include_timestamps.as_deref().or(q.get("include_timestamps").map(String::as_str)));
    if let Some(m) = state.poopey_model(form.model.as_deref().or(q.get("model").map(String::as_str))) {
        // `keywords` (ours) wins; otherwise OpenAI's `prompt` is read as a list of boost words
        let (words, loose) = match form.keywords.as_deref().or(q.get("keywords").map(String::as_str)) {
            Some(k) => (Some(k), false),
            None => (form.prompt.as_deref(), true),
        };
        let score = form.boost_score.as_deref().or(q.get("boost_score").map(String::as_str));
        return match poopey::submit(&state, m, audio, words, score, loose).await {
            Ok(r) => (StatusCode::OK, Json(r.openai())),
            Err(e) => err_json(e),
        };
    }
    let model = match state.model(form.model.as_deref().or(q.get("model").map(String::as_str))) {
        Ok(m) => m,
        Err(e) => return err_json((StatusCode::NOT_FOUND, e)),
    };
    // `keywords` (ours) wins; otherwise OpenAI's `prompt` is read as a list, but only for a model
    // that can boost — a prompt is advisory, so it never makes a request fail
    let keywords = form.keywords.as_deref().or(q.get("keywords").map(String::as_str));
    let tau = form.tau.as_deref().or(q.get("tau").map(String::as_str));
    let boost = match keywords {
        Some(k) => make_boost(&state, &model, Some(k), tau, false),
        None if model.model.spotter.is_some() => make_boost(&state, &model, form.prompt.as_deref(), tau, true),
        None => Ok(None),
    };
    let boost = match boost {
        Ok(b) => b,
        Err(e) => return err_json((StatusCode::BAD_REQUEST, e)),
    };
    match submit(&state, model, audio, boost).await {
        Ok(r) => {
            // usage in both shapes: OpenAI's duration, and token counts for a gateway that meters by
            // tokens (input = encoder frames of 80 ms, output = text tokens)
            let input_tokens = (r.audio_seconds * 12.5).round() as u64;
            let mut v = serde_json::json!({
                "text": r.text,
                "model": r.model,
                "usage": {"type": "duration", "seconds": r.audio_seconds.round() as u64,
                          "input_tokens": input_tokens, "output_tokens": r.n_tokens, "total_tokens": input_tokens + r.n_tokens as u64},
                "timing_ms": r.timing_ms,
            });
            // always on this route: a gateway may ask for `include_timestamps` only for
            // verbose_json and still build srt / vtt from `timestamps.word`
            let _ = want_ts;
            v["timestamps"] = serde_json::json!({"word": r.words});
            if let Some(k) = r.keywords {
                v["keywords"] = serde_json::to_value(k).unwrap();
            }
            (StatusCode::OK, Json(v))
        }
        Err(e) => err_json(e),
    }
}

async fn models(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let info: serde_json::Map<String, serde_json::Value> = state
        .models
        .iter()
        .map(|m| (m.name.clone(), serde_json::to_value(m.model.info()).unwrap()))
        .chain(state.poopey.iter().map(|m| (m.name.clone(), m.info())))
        .collect();
    // the default model's
    let backend = match state.poopey_model(None) {
        Some(m) => m.model.backend(),
        None => state.models.first().map(|m| m.model.backend()).unwrap_or_default(),
    };
    Json(serde_json::json!({
        "models": state.model_names(),
        "default": state.default_model,
        "backend": backend,
        "info": info,
    }))
}

/// a short-lived key for a browser session; only the master key may mint one
async fn session(State(state): State<Arc<AppState>>, headers: header::HeaderMap) -> (StatusCode, Json<serde_json::Value>) {
    let ok = match &state.api_key {
        None => true,
        Some(master) => bearer(&headers) == Some(master.as_str()),
    };
    if !ok {
        return unauthorized();
    }
    (StatusCode::OK, Json(serde_json::json!({"token": state.new_session(), "expires_in": state.session_ttl.as_secs()})))
}

async fn healthz(State(state): State<Arc<AppState>>) -> (StatusCode, Json<serde_json::Value>) {
    let draining = state.draining.load(Ordering::Relaxed);
    let body = serde_json::json!({
        "status": if draining { "draining" } else { "ok" }, "workers": state.workers, "batch": state.batch,
        "models": state.model_names(),
        "served": state.served.load(Ordering::Relaxed), "inflight": state.inflight.load(Ordering::Relaxed),
    });
    (if draining { StatusCode::SERVICE_UNAVAILABLE } else { StatusCode::OK }, Json(body))
}

/// liveness: the process is up — stays 200 while draining, unlike /healthz
async fn livez() -> &'static str {
    "ok\n"
}

/// Prometheus text format; the queue depth is what an autoscaler should scale on
async fn metrics(State(state): State<Arc<AppState>>) -> ([(header::HeaderName, &'static str); 1], String) {
    let body = format!(
        "# HELP asr_inflight requests queued or being decoded in this process\n# TYPE asr_inflight gauge\nasr_inflight {}\n\
         # HELP asr_served_total requests answered since start\n# TYPE asr_served_total counter\nasr_served_total {}\n\
         # HELP asr_workers worker threads (requests decoded at once)\n# TYPE asr_workers gauge\nasr_workers {}\n\
         # HELP asr_stream_sessions streaming sessions open right now\n# TYPE asr_stream_sessions gauge\nasr_stream_sessions {}\n\
         # HELP asr_draining 1 once the shutdown signal arrived\n# TYPE asr_draining gauge\nasr_draining {}\n",
        state.inflight.load(Ordering::Relaxed),
        state.served.load(Ordering::Relaxed),
        state.workers,
        state.streams.load(Ordering::Relaxed),
        state.draining.load(Ordering::Relaxed) as u8
    );
    ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], body)
}

/// While the server drains, every answer tells its client to close the connection: the client's
/// next request opens a new one, and the Service routes that to a pod that stays. A keep-alive
/// connection that is still there when the listener closes can lose the request its client sends
/// at that very moment (one of 34,918 requests in a rollout under 24 keep-alive clients, before
/// this).
async fn close_while_draining(State(state): State<Arc<AppState>>, req: axum::extract::Request, next: axum::middleware::Next) -> axum::response::Response {
    let mut res = next.run(req).await;
    if state.draining.load(Ordering::Relaxed) && res.status() != StatusCode::SWITCHING_PROTOCOLS {
        res.headers_mut().insert(header::CONNECTION, axum::http::HeaderValue::from_static("close"));
    }
    res
}

/// resolves when the listener should close: SIGTERM / ctrl-c, then `delay` seconds during which
/// /healthz answers 503 (the Service drops the pod) while requests are still accepted and served
/// and streaming sessions go on. The sessions are told to end when the delay is over, not at the
/// signal: a client whose session ends connects again at once, and for some seconds after the
/// signal the Service may still send it to this very pod, or only to pods that are leaving too
/// (in a rollout on GKE, sessions ended at the signal were refused four times each on average
/// before they found a pod that stays).
async fn drain(state: Arc<AppState>, delay: f64) {
    let term = async {
        #[cfg(unix)]
        {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(mut s) => {
                    s.recv().await;
                }
                Err(_) => std::future::pending::<()>().await,
            }
        }
        #[cfg(not(unix))]
        std::future::pending::<()>().await
    };
    tokio::select! {
        _ = tokio::signal::ctrl_c() => {}
        _ = term => {}
    }
    if delay < 0.0 {
        eprintln!("shutdown signal: exiting at once with {} in flight", state.inflight.load(Ordering::Relaxed));
        std::process::exit(0);
    }
    state.draining.store(true, Ordering::Relaxed);
    eprintln!(
        "shutdown signal: draining, {} in flight, {} streaming session(s), the listener closes in {delay} s",
        state.inflight.load(Ordering::Relaxed),
        state.streams.load(Ordering::Relaxed)
    );
    tokio::time::sleep(Duration::from_secs_f64(delay)).await;
    // (`send_replace`: the value is set also when no session is listening at this moment, for one
    // that subscribes an instant later)
    state.stop.send_replace(true);
    eprintln!(
        "the listener closes with {} in flight, {} streaming session(s) ending",
        state.inflight.load(Ordering::Relaxed),
        state.streams.load(Ordering::Relaxed)
    );
}

/// `NAME=DIR`, or a bare DIR whose last path component becomes the name
fn parse_model_arg(s: &str) -> (String, PathBuf) {
    if let Some((name, dir)) = s.split_once('=') {
        if !name.is_empty() && !name.contains('/') {
            return (name.to_string(), PathBuf::from(dir));
        }
    }
    let p = PathBuf::from(s);
    let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_else(|| "default".into());
    (name, p)
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();
    if let Some(p) = &args.precision {
        if !typhoon_asr::precision::is_choice(p) {
            eprintln!("--precision takes {}", typhoon_asr::precision::CHOICES);
            std::process::exit(2);
        }
        std::env::set_var("TYPHOON_PRECISION", p); // read once, before the first model is loaded
    }
    if let Some(b) = &args.beam {
        if typhoon_asr::decoder::BeamCfg::parse(b).is_none() {
            eprintln!("--beam takes N[,margin[,ctc_weight[,prune[,dur_margin]]]]");
            std::process::exit(2);
        }
        std::env::set_var("TYPHOON_BEAM", b);
    }
    if let Some(p) = &args.patch {
        if typhoon_asr::patch::PatchCfg::parse(p).is_none() && !matches!(p.as_str(), "0" | "off" | "none") {
            eprintln!("--patch takes off | margin[,dur_margin[,prune[,horizon[,max_alts[,ctc_weight[,theta[,depth[,script_margin[,script_horizon[,script_prune[,script_alts]]]]]]]]]]]");
            std::process::exit(2);
        }
        if args.batch_decode > 0 && typhoon_asr::patch::PatchCfg::parse(p).is_some() {
            eprintln!("--patch decodes inside the worker; it cannot be combined with --batch-decode");
            std::process::exit(2);
        }
        std::env::set_var("TYPHOON_PATCH", p);
    } else if args.batch_decode > 0 {
        eprintln!("--batch-decode: the shared batch decoder is greedy, patch decoding is off");
        std::env::set_var("TYPHOON_PATCH", "off");
    }
    if args.loop_guard {
        std::env::set_var("TYPHOON_LOOP_GUARD", "1");
    }
    if let Some(c) = &args.att_context {
        let ok = c.split_once(',').map_or(false, |(l, r)| l.trim().parse::<i64>().is_ok() && r.trim().parse::<i64>().is_ok());
        if !ok {
            eprintln!("--att-context takes L,R (encoder frames, -1 = unlimited), e.g. 70,6");
            std::process::exit(2);
        }
        std::env::set_var("TYPHOON_ATT_CONTEXT", c);
    }
    typhoon_asr::tune_allocator();
    // engine-internal parallelism off: one request per worker thread
    typhoon_asr::pool::init(1); // one request = one worker thread, the engine itself runs serially
    rayon::ThreadPoolBuilder::new().num_threads(1).build_global().ok();
    let mut specs = args.models.clone();
    if let Some(dir) = &args.models_dir {
        let mut found: Vec<_> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.join("config.json").is_file() && p.join("model.safetensors").is_file())
            // the transliterator the keyword pipeline keeps next to the models (`translit/`) also has a
            // config.json + model.safetensors; an ASR checkpoint's config carries an `encoder` section
            .filter(|p| std::fs::read_to_string(p.join("config.json")).ok()
                .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
                .map_or(false, |c| c.get("encoder").is_some()) || typhoon_asr::poopey::is_poopey_dir(p))
            .collect();
        found.sort();
        for p in found {
            specs.push(p.to_string_lossy().to_string());
        }
    }
    if specs.is_empty() {
        anyhow::bail!("no model: pass --model NAME=DIR (repeatable) or --models-dir DIR");
    }
    let mut loaded = Vec::new();
    let mut loaded_poopey = Vec::new();
    // the default model: the first one named, unless --default-model names another
    let mut default_model = parse_model_arg(&specs[0]).0;
    for spec in &specs {
        let (name, dir) = parse_model_arg(spec);
        let t = Instant::now();
        if typhoon_asr::poopey::is_poopey_dir(&dir) {
            loaded_poopey.push(Arc::new(poopey::Loaded::load(name, &dir)?));
            continue;
        }
        let model = Arc::new(Model::load(&dir)?);
        eprintln!("model `{name}` loaded from {} in {:.0} ms, backend {}, {}", dir.display(), t.elapsed().as_secs_f64() * 1000.0, model.backend(), serde_json::to_string(&model.info())?);
        let batcher = if args.batch_decode > 0 { Some(Batcher::new(args.batch_decode)) } else { None };
        loaded.push(Arc::new(LoadedModel { name, model, batcher }));
    }
    if let Some(d) = &args.default_model {
        match loaded.iter().position(|m| &m.name == d) {
            Some(i) => { let m = loaded.remove(i); loaded.insert(0, m); }
            None if loaded_poopey.iter().any(|m| &m.name == d) => {}
            None => anyhow::bail!("--default-model {d}: not among the loaded models {:?}", loaded.iter().map(|m| m.name.as_str()).chain(loaded_poopey.iter().map(|m| m.name.as_str())).collect::<Vec<_>>()),
        }
        default_model = d.clone();
    }
    let (tx, rx) = crossbeam_channel::unbounded::<Work>();
    let (max_batch, max_seconds) = (args.batch.max(1), args.batch_seconds);
    if max_batch > 1 {
        eprintln!("batching: a worker takes up to {max_batch} waiting requests ({max_seconds} s of audio) per pass");
    }
    let workers = args.workers;
    for i in 0..args.workers {
        let r = rx.clone();
        std::thread::Builder::new().name(format!("asr-worker-{i}")).spawn(move || {
            if std::env::var("TYPHOON_PIN").is_ok() {
                typhoon_asr::pool::pin_thread(i);
            }
            worker_loop(r, workers, max_batch, max_seconds)
        })?;
    }
    // warm up every worker with every model
    {
        let mut buf = Vec::new();
        let spec = hound::WavSpec { channels: 1, sample_rate: 16000, bits_per_sample: 16, sample_format: hound::SampleFormat::Int };
        let mut w = hound::WavWriter::new(Cursor::new(&mut buf), spec)?;
        for i in 0..16000 {
            w.write_sample(((i as f32 * 0.05).sin() * 3000.0) as i16)?;
        }
        w.finalize()?;
        let wav = Bytes::from(buf);
        let mut waits = Vec::new();
        for m in &loaded {
            for _ in 0..args.workers * 2 {
                let (rt, rr) = oneshot::channel();
                tx.send(Work::Job(Job { input: JobInput::Wav(wav.clone()), model: m.clone(), boost: None, enqueued: Instant::now(), reply: rt })).unwrap();
                waits.push(rr);
            }
        }
        for m in &loaded_poopey {
            for _ in 0..args.workers * 2 {
                waits.push(poopey::warm_up(&tx, m.clone(), wav.clone()));
            }
        }
        for w in waits {
            let _ = w.await;
        }
    }
    if args.api_key.is_some() {
        eprintln!("API key required (Bearer / ?key=); session tokens live {} s", args.session_ttl);
    }
    let state = Arc::new(AppState {
        tx,
        models: loaded,
        poopey: loaded_poopey,
        default_model,
        workers: args.workers,
        batch: max_batch,
        served: AtomicU64::new(0),
        inflight: AtomicU64::new(0),
        streams: AtomicU64::new(0),
        stream: stream::StreamLimits::new(args.stream_idle_timeout, args.stream_backlog),
        max_audio_s: args.max_audio.max(0.0),
        draining: AtomicBool::new(false),
        stop: tokio::sync::watch::channel(false).0,
        api_key: args.api_key.clone(),
        sessions: Mutex::new(HashMap::new()),
        session_ttl: Duration::from_secs(args.session_ttl),
        ffmpeg: args.ffmpeg.clone(),
        kw_cache: Mutex::new(HashMap::new()),
        kws_pipeline: args.kws_pipeline.clone(),
    });
    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods([axum::http::Method::GET, axum::http::Method::POST, axum::http::Method::OPTIONS])
        .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION]);
    let mut app = Router::new()
        .route("/", get(index))
        .route("/v1/stream", get(stream::ws_handler))
        .route("/v1/transcribe", post(transcribe))
        .route("/v1/audio/transcriptions", post(openai_transcriptions))
        .route("/v1/models", get(models))
        .route("/v1/session", post(session))
        .route("/healthz", get(healthz))
        .route("/livez", get(livez))
        .route("/metrics", get(metrics));
    if let Some(dir) = &args.samples {
        eprintln!("samples: serving {} at /samples/", dir.display());
        app = app.nest_service("/samples", tower_http::services::ServeDir::new(dir));
    }
    let shutdown = drain(state.clone(), args.drain_delay);
    let open_streams = state.clone();
    let app = app
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(cors)
        .layer(axum::middleware::from_fn_with_state(state.clone(), close_while_draining))
        .with_state(state);
    let addr = format!("{}:{}", args.host, args.port);
    eprintln!("listening on http://{addr}");
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    // no Nagle: the events of a stream are small frames in quick succession, and one must not wait
    // for the acknowledgement of the one before it
    axum::serve(listener, app).tcp_nodelay(true).with_graceful_shutdown(shutdown).await?;
    // the streaming sessions were told to end when the signal came; one whose last decode is still
    // running is not a request in flight for the listener, so it is waited for here
    let open = open_streams.streams.load(Ordering::Relaxed);
    if open > 0 && args.drain_streams > 0.0 {
        eprintln!("{open} streaming session(s) still ending: waiting up to {} s", args.drain_streams);
        let until = Instant::now() + Duration::from_secs_f64(args.drain_streams);
        while open_streams.streams.load(Ordering::Relaxed) > 0 && Instant::now() < until {
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    let cut = open_streams.streams.load(Ordering::Relaxed);
    if cut > 0 {
        eprintln!("drained, exiting with {cut} streaming session(s) cut");
    } else {
        eprintln!("drained, exiting");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_keywords;

    /// the shapes a request may send (the parser's own tests are in the library's `kws`)
    #[test]
    fn keyword_lists_in_every_shape() {
        let texts = |s: &str, loose: bool| parse_keywords(s, loose).unwrap().iter().map(|e| e.text.clone()).collect::<Vec<_>>();
        assert_eq!(texts("ฉะเชิงเทรา, กรุงเทพ ,,\nTyphoon", false), vec!["ฉะเชิงเทรา", "กรุงเทพ", "Typhoon"]);
        assert_eq!(texts(r#"["a", " b ", "", "a"]"#, false), vec!["a", "b"]);
        assert_eq!(texts("New York, Bangkok", true), vec!["New", "York", "Bangkok"]);
        let e = parse_keywords(r#"["Linux = ลินุกซ์ | ลีนุกซ์", {"text": "Silicon Valley", "spoken": "ซิลิคอนวัลเลย์", "tau": -5}]"#, false).unwrap();
        assert_eq!(e.iter().map(|e| (e.text.as_str(), e.spoken.len(), e.tau)).collect::<Vec<_>>(), vec![("Linux", 2, None), ("Silicon Valley", 1, Some(-5.0))]);
    }
}
