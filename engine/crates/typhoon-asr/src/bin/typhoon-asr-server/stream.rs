//! WebSocket streaming: `GET /v1/stream?key=…&model=…[&keywords=…&tau=…]` (upgrade). The client
//! sends binary frames of 16 kHz mono PCM16 (any size, ~100 ms recommended) and optionally the
//! text message `{"type":"end"}`; the server sends JSON events (with `keywords: [...]`, the hits
//! of the segment, when the session has a keyword list):
//!
//!   {"type":"ready"}
//!   {"type":"partial","segment":k,"text":"…","start_s":..,"end_s":..,"decode_ms":..}
//!   {"type":"final",  "segment":k,"text":"…","start_s":..,"end_s":..,"decode_ms":..}
//!   {"type":"done","segments":n,"audio_s":..}
//!
//! An offline (full-context) checkpoint streams per *segment*: an energy VAD splits the audio at
//! pauses (≥ 700 ms of silence after speech) or at 15 s (cut at the quietest 20 ms frame of the
//! last 3 s); while a segment is open it is re-decoded from its start every ~480 ms of new audio
//! and sent as `partial` (whose text may change); when it closes the last decode is sent as
//! `final`. One decode per session is in flight at a time.
//!
//! A cache-aware streaming checkpoint (`Model::stream_cfg`) streams for real: one thread
//! per connection owns a `StreamSession`, the audio goes in as it arrives and every 560 ms chunk's
//! new tokens come back as a `partial` whose text never changes (`"stable": true`); the VAD's cut
//! (or the end) finishes the segment - the last partial chunk, keyword boosting over the
//! segment's encoder frames - and sends the `final`. The same events, so the test page and
//! clients need not know which kind of checkpoint they talk to.
//!
//! Three limits hold for either kind (`StreamLimits`, the server's `--stream-idle-timeout` and
//! `--stream-backlog`):
//!
//! * a client that sends nothing for the idle time is taken to have said end: the open segment gets
//!   its final and `done` carries `"reason":"idle"`. Any message counts, a ping too;
//! * a session holds at most the backlog of audio that is not decoded yet. Past it the socket is left
//!   unread until the engine has caught up, so a client that sends faster than the engine decodes
//!   is slowed down by TCP instead of filling memory;
//! * one message is at most `MAX_MESSAGE` bytes (32 s of audio); a longer one closes the connection.
//!
//! When the server stops - at the end of the drain delay that follows its shutdown signal - every
//! open session is ended the same way: the final of the open segment, then `done` with
//! `"reason":"shutdown"`, so that its client can connect again (to another instance) knowing what
//! it has; a connection that arrives after that is refused with 503. Audio that arrives once a
//! session is ending is not part of it: `audio_s` of `done` is what the session took.
//!
//! The server ends a connection with the closing handshake (`close`): its close frame, then it
//! reads until the client's.

use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        Query, State,
    },
    http::{header, StatusCode},
    response::{IntoResponse, Response},
};
use serde_json::json;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{mpsc, oneshot};

use crate::{make_boost, AppState, Job, JobBoost, JobInput, LoadedModel, TranscribeResponse};
use typhoon_asr::StreamSession;

const SR: usize = 16000;
const FRAME: usize = 320; // 20 ms VAD frame
const PACKET: usize = SR / 10; // 100 ms: what one command to a cache-aware session's engine thread holds at most
/// bytes of one WebSocket message (and frame): 32 s of 16 kHz PCM16
pub(crate) const MAX_MESSAGE: usize = 1 << 20;
const PARTIAL_EVERY: usize = SR * 48 / 100; // 480 ms of new audio
const SILENCE_END_MS: usize = 700;
const MAX_SEGMENT_S: usize = 15;
const PRE_ROLL: usize = SR / 2; // keep 0.5 s before speech onset
const IDLE_TRIM_S: usize = 5;
/// how long the server waits for the client's close frame after its own
const CLOSE_WAIT: Duration = Duration::from_secs(3);

/// What a streaming session may take (`--stream-idle-timeout`, `--stream-backlog`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StreamLimits {
    /// a client silent for this long is taken to have said end; `None`: never
    pub(crate) idle: Option<Duration>,
    /// samples a session may hold that are not decoded yet before the socket is left unread
    pub(crate) backlog: usize,
}

impl StreamLimits {
    pub(crate) fn new(idle_s: f64, backlog_s: f64) -> Self {
        StreamLimits {
            idle: (idle_s > 0.0).then(|| Duration::from_secs_f64(idle_s)),
            backlog: ((backlog_s.max(0.0) * SR as f64) as usize).max(PACKET),
        }
    }

    /// when the idle time is over, counted from `heard` (far away when there is no limit)
    fn deadline(&self, heard: tokio::time::Instant) -> tokio::time::Instant {
        heard + self.idle.unwrap_or(Duration::from_secs(365 * 24 * 3600))
    }
}

/// An open streaming session, counted in `AppState::streams` (`asr_stream_sessions` of /metrics) for
/// as long as it lives.
struct Open(Arc<AppState>);

impl Open {
    fn new(state: &Arc<AppState>) -> Self {
        state.streams.fetch_add(1, Ordering::Relaxed);
        Open(state.clone())
    }
}

impl Drop for Open {
    fn drop(&mut self) {
        self.0.streams.fetch_sub(1, Ordering::Relaxed);
    }
}

/// `reason`: why the server ended the session when it was not the client (`idle`, `shutdown`)
fn done_event(segments: usize, audio_samples: usize, t0: Instant, reason: Option<&'static str>) -> serde_json::Value {
    let mut ev = json!({"type": "done", "segments": segments, "audio_s": audio_samples as f64 / SR as f64, "session_s": t0.elapsed().as_secs_f64()});
    if let Some(r) = reason {
        ev["reason"] = json!(r);
    }
    ev
}

/// Closes the connection from the server's side: the close frame, then whatever the client still
/// sends is read and dropped until its own close frame arrives (or `CLOSE_WAIT` is over).
///
/// The reading is what lets the last events arrive. A socket that is closed with unread data in it
/// is reset by the kernel, and a reset discards what was written just before - so a client that
/// was still sending audio when the server ended its session lost the close frame, `done`, or the
/// final before it (15 of 50 sessions in a rollout under 30 talking clients, before this).
async fn close(socket: &mut WebSocket) {
    if socket.send(Message::Close(None)).await.is_err() {
        return;
    }
    let _ = tokio::time::timeout(CLOSE_WAIT, async { while let Some(Ok(_)) = socket.recv().await {} }).await;
}

/// Resolves when the server has been asked to stop (also when it already had been).
async fn stopping(stop: &mut tokio::sync::watch::Receiver<bool>) {
    while !*stop.borrow_and_update() {
        if stop.changed().await.is_err() {
            return std::future::pending().await; // the sender is gone with the server: nothing more to wait for
        }
    }
}

pub async fn ws_handler(
    ws: WebSocketUpgrade,
    State(state): State<Arc<AppState>>,
    Query(q): Query<HashMap<String, String>>,
    headers: header::HeaderMap,
) -> Response {
    let key_ok = state.key_ok(q.get("key").map(String::as_str))
        || state.key_ok(headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer ")));
    if !key_ok {
        return (StatusCode::UNAUTHORIZED, "missing or wrong API key (?key=… or Authorization: Bearer …)").into_response();
    }
    if *state.stop.borrow() {
        return (StatusCode::SERVICE_UNAVAILABLE, "the server is shutting down: connect again").into_response();
    }
    if let Some(m) = state.poopey_model(q.get("model").map(String::as_str)) {
        // a PoopeyASR model streams with its own chunked stream (`poopey::stream_thread`)
        let boost = match crate::poopey::boost_of(&m, q.get("keywords").map(String::as_str), q.get("boost_score").map(String::as_str), false) {
            Ok(b) => b,
            Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
        };
        let ws = ws.max_message_size(MAX_MESSAGE).max_frame_size(MAX_MESSAGE);
        let name = m.name.clone();
        return ws.on_upgrade(move |socket| session_engine(socket, state, name, "poopey", move |rx, tx| crate::poopey::stream_thread(m, boost, rx, tx)));
    }
    let model = match state.model(q.get("model").map(String::as_str)) {
        Ok(m) => m,
        Err(e) => return (StatusCode::NOT_FOUND, e).into_response(),
    };
    let boost = match make_boost(&state, &model, q.get("keywords").map(String::as_str), q.get("tau").map(String::as_str), false) {
        Ok(b) => b,
        Err(e) => return (StatusCode::BAD_REQUEST, e).into_response(),
    };
    let ws = ws.max_message_size(MAX_MESSAGE).max_frame_size(MAX_MESSAGE);
    if model.model.stream_cfg().is_some() && model.model.global_norm().is_some() {
        return ws.on_upgrade(move |socket| session_cache(socket, state, model, boost));
    }
    ws.on_upgrade(move |socket| session(socket, state, model, boost))
}

pub(crate) enum Cmd {
    Audio(Vec<f32>),
    /// end of a segment (`emit`: it had speech, send its final)
    Cut { emit: bool },
    End { emit: bool },
}

/// The engine side of a cache-aware stream: every packet goes through the session as it arrives;
/// a segment's final is the transcript of its stream (keyword boosting included).
fn stream_thread(model: Arc<LoadedModel>, boost: Option<JobBoost>, mut rx: mpsc::Receiver<Cmd>, tx: mpsc::UnboundedSender<serde_json::Value>) {
    let m = &*model.model;
    // the final of a segment is the model's own decode over all its frames when patch (or beam)
    // decoding is on (the server's --patch): the partials stay greedy and stable
    let polish = m.patch.is_some() || m.beam.is_some();
    let mut ses = match StreamSession::with_polish(m, polish) {
        Ok(s) => s,
        Err(e) => {
            let _ = tx.send(json!({"type": "error", "error": e.to_string()}));
            return;
        }
    };
    let mut seg_idx = 0usize;
    let mut seg_start_s = 0.0f64;
    let mut audio_s = 0.0f64;
    let mut compute_ms = 0.0f64;
    while let Some(cmd) = rx.blocking_recv() {
        match cmd {
            Cmd::Audio(s) => {
                audio_s += s.len() as f64 / SR as f64;
                let t0 = Instant::now();
                let new = ses.push(&s);
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                compute_ms += ms;
                if !new.is_empty() {
                    let _ = tx.send(json!({
                        "type": "partial", "segment": seg_idx, "text": ses.text(), "stable": true,
                        "start_s": seg_start_s, "end_s": audio_s, "decode_ms": ms, "step": ses.steps(),
                    }));
                }
            }
            Cmd::Cut { emit } | Cmd::End { emit } => {
                let t0 = Instant::now();
                ses.finish();
                let tr = ses.transcript(boost.as_ref().map(|b| b.as_boost()));
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                compute_ms += ms;
                if emit {
                    match tr {
                        Ok(t) => {
                            let mut ev = json!({
                                "type": "final", "segment": seg_idx, "text": t.text, "start_s": seg_start_s, "end_s": audio_s,
                                "decode_ms": ms, "compute_ms": compute_ms, "steps": ses.steps(), "n_tokens": t.tokens.len(),
                            });
                            if boost.is_some() {
                                let off = seg_start_s as f32;
                                ev["keywords"] = serde_json::to_value(
                                    t.keywords.iter().map(|h| json!({"text": h.text, "start_s": h.start_s + off, "end_s": h.end_s + off, "score": h.score})).collect::<Vec<_>>(),
                                )
                                .unwrap();
                            }
                            eprintln!("stream {} seg {} final {:.1}-{:.1}s {} steps, {:.0} ms compute, last {:.1} ms, {} chars", model.name, seg_idx, seg_start_s, audio_s, ses.steps(), compute_ms, ms, t.text.chars().count());
                            let _ = tx.send(ev);
                        }
                        Err(e) => {
                            let _ = tx.send(json!({"type": "error", "segment": seg_idx, "error": e.to_string()}));
                        }
                    }
                }
                seg_idx += 1;
                seg_start_s = audio_s;
                compute_ms = 0.0;
                if matches!(cmd, Cmd::End { .. }) {
                    break;
                }
                ses = match StreamSession::with_polish(m, polish) {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = tx.send(json!({"type": "error", "error": e.to_string()}));
                        return;
                    }
                };
            }
        }
    }
}

/// The WebSocket side of a cache-aware stream: the VAD segments the audio as in `session`, the
/// engine thread does the rest; its events are forwarded as they come.
///
/// The audio goes to the engine thread in packets of at most 100 ms through a queue that holds the
/// session's backlog and no more. A message's packets wait in `outbox` for room in that queue, and
/// the socket is not read while any of them waits: a client that is faster than the engine is held
/// back by TCP, and the events of the engine keep flowing meanwhile.
async fn session_cache(socket: WebSocket, state: Arc<AppState>, model: Arc<LoadedModel>, boost: Option<JobBoost>) {
    let name = model.name.clone();
    session_engine(socket, state, name, "cache-aware", move |cmd_rx, ev_tx| stream_thread(model, boost, cmd_rx, ev_tx)).await
}

/// `session_cache` for any engine that streams on a thread of its own: `engine` gets the
/// session's commands and sends its events (`kind` is what `ready` calls the streaming).
pub(crate) async fn session_engine<F>(mut socket: WebSocket, state: Arc<AppState>, name: String, kind: &'static str, engine: F)
where
    F: FnOnce(mpsc::Receiver<Cmd>, mpsc::UnboundedSender<serde_json::Value>) + Send + 'static,
{
    let _open = Open::new(&state);
    let limits = state.stream;
    let (ev_tx, mut ev_rx) = mpsc::unbounded_channel::<serde_json::Value>();
    let (cmd_tx, cmd_rx) = mpsc::channel::<Cmd>((limits.backlog / PACKET).max(1));
    std::thread::Builder::new().name("stream".into()).spawn(move || engine(cmd_rx, ev_tx)).expect("stream thread");
    let mut seg = Segmenter::new();
    let mut outbox: VecDeque<Cmd> = VecDeque::new();
    let mut finals_sent = 0usize;
    let mut ended = false;
    let mut reason: Option<&'static str> = None;
    let mut stop = state.stop.subscribe();
    let t0 = Instant::now();
    // the last message of the client, or the moment the socket was read again after a wait for the engine
    let mut heard = tokio::time::Instant::now();
    let _ = socket.send(Message::Text(json!({"type": "ready", "model": name, "streaming": kind}).to_string())).await;
    loop {
        let reading = !ended && outbox.is_empty();
        tokio::select! {
            msg = socket.recv(), if reading => {
                heard = tokio::time::Instant::now();
                match msg {
                    Some(Ok(Message::Binary(b))) => {
                        // packet by packet, the VAD after each: a cut lands within 100 ms of where it belongs
                        // however much audio one message carries
                        for packet in b.chunks(2 * PACKET) {
                            let n0 = seg.audio.len();
                            seg.push_i16le(packet);
                            outbox.push_back(Cmd::Audio(seg.audio[n0..].to_vec()));
                            if let Some(_cut) = seg.advance() {
                                // the segment ends now (the pause it was cut in is silence either way)
                                let emit = seg.speech_seen;
                                let cut = seg.total();
                                seg.start_next(cut);
                                outbox.push_back(Cmd::Cut { emit });
                            }
                            seg.trim(seg.seg_start);
                        }
                    }
                    Some(Ok(Message::Text(t))) if t.contains("\"end\"") => {
                        ended = true;
                        outbox.push_back(Cmd::End { emit: seg.speech_seen });
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => {
                        ended = true;
                        outbox.push_back(Cmd::End { emit: seg.speech_seen });
                    }
                    Some(Ok(_)) => {}
                }
            }
            permit = cmd_tx.reserve(), if !outbox.is_empty() => {
                match permit {
                    Ok(room) => {
                        room.send(outbox.pop_front().expect("the branch is taken with a command waiting"));
                        if outbox.is_empty() {
                            heard = tokio::time::Instant::now();
                        }
                    }
                    // the engine thread has returned (it could not create a session): nothing more goes
                    // to it, what it said is forwarded and the session ends
                    Err(_) => {
                        ended = true;
                        outbox.clear();
                    }
                }
            }
            ev = ev_rx.recv() => {
                match ev {
                    Some(ev) => {
                        if ev["type"] == "final" { finals_sent += 1; }
                        if socket.send(Message::Text(ev.to_string())).await.is_err() { break; }
                    }
                    None => {
                        // the engine thread is done (End processed)
                        let _ = socket.send(Message::Text(done_event(finals_sent, seg.total(), t0, reason).to_string())).await;
                        close(&mut socket).await;
                        break;
                    }
                }
            }
            _ = tokio::time::sleep_until(limits.deadline(heard)), if reading && limits.idle.is_some() => {
                // nothing from the client for the idle time: as if it had said end
                ended = true;
                reason = Some("idle");
                outbox.push_back(Cmd::End { emit: seg.speech_seen });
            }
            _ = stopping(&mut stop), if !ended => {
                // the server is stopping: the same, after the audio that is still on its way to the engine
                ended = true;
                reason = Some("shutdown");
                outbox.push_back(Cmd::End { emit: seg.speech_seen });
            }
        }
    }
}

struct DecodeResult {
    segment: usize,
    kind: &'static str,
    start: usize,
    end: usize,
    result: Result<TranscribeResponse, String>,
    wall_ms: f64,
}

struct Segmenter {
    audio: Vec<f32>, // samples since `base`
    base: usize,     // absolute index of audio[0]
    seg_start: usize, // absolute
    seg_idx: usize,
    speech_seen: bool,
    silence_ms: usize,
    noise_floor: f32,
    frame_rms: Vec<(usize, f32)>, // (absolute start, rms) for frames in the open segment
    vad_pos: usize,               // absolute index up to which VAD has run
    last_partial_end: usize,      // absolute
}

impl Segmenter {
    fn new() -> Self {
        Segmenter {
            audio: Vec::new(),
            base: 0,
            seg_start: 0,
            seg_idx: 0,
            speech_seen: false,
            silence_ms: 0,
            noise_floor: 0.003,
            frame_rms: Vec::new(),
            vad_pos: 0,
            last_partial_end: 0,
        }
    }

    fn total(&self) -> usize {
        self.base + self.audio.len()
    }

    fn slice(&self, start: usize, end: usize) -> Vec<f32> {
        let s = start.max(self.base).min(self.total());
        let e = end.max(s).min(self.total());
        self.audio[s - self.base..e - self.base].to_vec()
    }

    fn push_i16le(&mut self, bytes: &[u8]) {
        self.audio.reserve(bytes.len() / 2);
        for ch in bytes.chunks_exact(2) {
            self.audio.push(i16::from_le_bytes([ch[0], ch[1]]) as f32 / 32768.0);
        }
    }

    /// Run the VAD over new frames. Returns Some(cut) when the open segment should be finalised
    /// at absolute sample `cut`.
    fn advance(&mut self) -> Option<usize> {
        let total = self.total();
        let mut cut = None;
        while self.vad_pos + FRAME <= total && cut.is_none() {
            let f = &self.audio[self.vad_pos - self.base..self.vad_pos - self.base + FRAME];
            let rms = (f.iter().map(|v| v * v).sum::<f32>() / FRAME as f32).sqrt();
            if rms < self.noise_floor {
                self.noise_floor = 0.9 * self.noise_floor + 0.1 * rms;
            } else {
                self.noise_floor = (self.noise_floor * 1.002).min(0.02);
            }
            let voice = rms > (3.0 * self.noise_floor).max(0.004);
            if voice {
                if !self.speech_seen {
                    self.speech_seen = true;
                    self.seg_start = self.seg_start.max(self.base);
                    self.frame_rms.clear();
                    self.last_partial_end = self.seg_start;
                }
                self.silence_ms = 0;
            } else {
                self.silence_ms += 20;
            }
            if self.speech_seen {
                self.frame_rms.push((self.vad_pos, rms));
            }
            self.vad_pos += FRAME;
            if self.speech_seen {
                let seg_len = self.vad_pos.saturating_sub(self.seg_start);
                if self.silence_ms >= SILENCE_END_MS {
                    // end of utterance: cut in the middle of the pause
                    cut = Some(self.vad_pos - (SILENCE_END_MS / 20 / 2) * FRAME);
                } else if seg_len >= MAX_SEGMENT_S * SR {
                    // too long: cut at the quietest frame of the last 3 s
                    let from = self.vad_pos.saturating_sub(3 * SR);
                    let q = self.frame_rms.iter().filter(|(p, _)| *p >= from).min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                    cut = Some(q.map(|(p, _)| *p + FRAME / 2).unwrap_or(self.vad_pos));
                }
            } else if self.vad_pos.saturating_sub(self.seg_start) > IDLE_TRIM_S * SR {
                // nothing but silence: slide the segment start along
                self.seg_start = self.vad_pos - PRE_ROLL;
            }
        }
        cut
    }

    /// drop audio older than `oldest_needed` (the start of the open segment or of a segment whose
    /// final decode is still pending), keeping one extra second
    fn trim(&mut self, oldest_needed: usize) {
        let keep_from = oldest_needed.min(self.seg_start).saturating_sub(SR);
        if keep_from > self.base + 30 * SR {
            let n = keep_from - self.base;
            self.audio.drain(..n);
            self.base = keep_from;
        }
    }

    fn start_next(&mut self, cut: usize) {
        self.seg_idx += 1;
        self.seg_start = cut;
        self.speech_seen = false;
        self.silence_ms = 0;
        self.frame_rms.clear();
        self.last_partial_end = cut;
    }

    fn partial_due(&self) -> bool {
        self.speech_seen && self.vad_pos >= self.last_partial_end + PARTIAL_EVERY
    }
}

/// A streaming session of an offline checkpoint: the segments the VAD closes are decoded through
/// the worker pool, one job in flight at a time (the pool answers in any order), the queued finals
/// first and then a partial of the open segment.
///
/// The closed segments that wait for their decode are the session's backlog: while they hold more
/// audio than the limit the socket is left unread. Whenever no job is in flight the queue of finals
/// has been worked off - a final that is not decoded (a segment of one frame, the pool gone) is
/// passed over for the one behind it - so the loop never waits for something that cannot come.
async fn session(mut socket: WebSocket, state: Arc<AppState>, model: Arc<LoadedModel>, boost: Option<JobBoost>) {
    let _open = Open::new(&state);
    let limits = state.stream;
    let (res_tx, mut res_rx) = mpsc::unbounded_channel::<DecodeResult>();
    let mut seg = Segmenter::new();
    let mut busy = false;
    let mut pending_finals: VecDeque<(usize, usize, usize)> = VecDeque::new(); // (segment, start, cut)
    let mut ending = false;
    let mut reason: Option<&'static str> = None;
    let mut stop = state.stop.subscribe();
    let mut finals_sent = 0usize;
    let t0 = Instant::now();
    let mut heard = tokio::time::Instant::now();
    let mut was_reading = true;

    let _ = socket
        .send(Message::Text(json!({"type": "ready", "model": model.name, "keywords": boost.as_ref().map(|b| b.keywords.len())}).to_string()))
        .await;

    let submit = |state: &Arc<AppState>, res_tx: &mpsc::UnboundedSender<DecodeResult>, segment: usize, kind: &'static str, start: usize, end: usize, samples: Vec<f32>| {
        let (tx, rx) = oneshot::channel();
        let job = Job { input: JobInput::Samples(samples), model: model.clone(), boost: boost.clone(), enqueued: Instant::now(), reply: tx };
        if state.tx.send(crate::Work::Job(job)).is_err() {
            return false;
        }
        let res_tx = res_tx.clone();
        let started = Instant::now();
        tokio::spawn(async move {
            let result = match rx.await {
                Ok(r) => r,
                Err(_) => Err("worker dropped".into()),
            };
            let _ = res_tx.send(DecodeResult { segment, kind, start, end, result, wall_ms: started.elapsed().as_secs_f64() * 1000.0 });
        });
        true
    };

    loop {
        let waiting: usize = pending_finals.iter().map(|f| f.2 - f.1).sum();
        let reading = waiting <= limits.backlog;
        if reading && !was_reading {
            heard = tokio::time::Instant::now();
        }
        was_reading = reading;
        tokio::select! {
            msg = socket.recv(), if reading => {
                heard = tokio::time::Instant::now();
                match msg {
                    // (audio that arrives once the session is ending is not part of it)
                    Some(Ok(Message::Binary(b))) if !ending => {
                        seg.push_i16le(&b);
                        // every pause of the message, not only its first
                        while let Some(cut) = seg.advance() {
                            let cut = cut.max(seg.seg_start + FRAME).min(seg.total());
                            pending_finals.push_back((seg.seg_idx, seg.seg_start, cut));
                            seg.start_next(cut);
                        }
                        let oldest = pending_finals.front().map(|f| f.1).unwrap_or(seg.seg_start);
                        seg.trim(oldest);
                    }
                    Some(Ok(Message::Text(t))) => {
                        if t.contains("\"end\"") {
                            ending = true;
                            if seg.speech_seen {
                                pending_finals.push_back((seg.seg_idx, seg.seg_start, seg.total()));
                                let cut = seg.total();
                                seg.start_next(cut);
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None | Some(Err(_)) => {
                        if seg.speech_seen && !ending {
                            pending_finals.push_back((seg.seg_idx, seg.seg_start, seg.total()));
                            let cut = seg.total();
                            seg.start_next(cut);
                            ending = true;
                        } else {
                            break;
                        }
                    }
                    Some(Ok(_)) => {}
                }
            }
            Some(r) = res_rx.recv() => {
                busy = false;
                match &r.result {
                    Ok(t) => eprintln!("stream {} seg {} {} {:.1}-{:.1}s decode {:.0} ms queue {:.0} ms {} chars", model.name, r.segment, r.kind, r.start as f64 / SR as f64, r.end as f64 / SR as f64, t.timing_ms.total, t.timing_ms.queue, t.text.chars().count()),
                    Err(e) => eprintln!("stream {} seg {} {} error: {e}", model.name, r.segment, r.kind),
                }
                let ev = match r.result {
                    Ok(t) => {
                        let mut ev = json!({
                            "type": r.kind, "segment": r.segment, "text": t.text,
                            "start_s": r.start as f64 / SR as f64, "end_s": r.end as f64 / SR as f64,
                            "decode_ms": t.timing_ms.total, "queue_ms": t.timing_ms.queue, "wall_ms": r.wall_ms,
                        });
                        if let Some(k) = t.keywords {
                            // hit times are relative to the segment: shift them to the session's clock
                            let off = r.start as f32 / SR as f32;
                            ev["keywords"] = serde_json::to_value(
                                k.into_iter().map(|h| json!({"text": h.text, "start_s": h.start_s + off, "end_s": h.end_s + off, "score": h.score})).collect::<Vec<_>>(),
                            )
                            .unwrap();
                        }
                        ev
                    }
                    Err(e) => json!({"type": "error", "segment": r.segment, "error": e}),
                };
                if r.kind == "final" { finals_sent += 1; }
                if socket.send(Message::Text(ev.to_string())).await.is_err() { break; }
            }
            _ = tokio::time::sleep_until(limits.deadline(heard)), if reading && !ending && limits.idle.is_some() => {
                // nothing from the client for the idle time: as if it had said end
                ending = true;
                reason = Some("idle");
                if seg.speech_seen {
                    pending_finals.push_back((seg.seg_idx, seg.seg_start, seg.total()));
                    let cut = seg.total();
                    seg.start_next(cut);
                }
            }
            _ = stopping(&mut stop), if !ending => {
                // the server is stopping: the same
                ending = true;
                reason = Some("shutdown");
                if seg.speech_seen {
                    pending_finals.push_back((seg.seg_idx, seg.seg_start, seg.total()));
                    let cut = seg.total();
                    seg.start_next(cut);
                }
            }
        }
        // one decode at a time: the queued finals first, then a partial. A final that is not decoded
        // must not hold up the ones behind it, so the queue is worked off until a job is out or it is empty
        if !busy {
            while let Some((sidx, start, cut)) = pending_finals.pop_front() {
                if cut > start + FRAME {
                    let samples = seg.slice(start, cut);
                    if submit(&state, &res_tx, sidx, "final", start, cut, samples) {
                        busy = true;
                        break;
                    }
                }
            }
            if !busy && !ending && seg.partial_due() {
                let end = seg.vad_pos;
                seg.last_partial_end = end;
                let samples = seg.slice(seg.seg_start, end);
                busy = submit(&state, &res_tx, seg.seg_idx, "partial", seg.seg_start, end, samples);
            }
        }
        if ending && !busy && pending_finals.is_empty() {
            let _ = socket.send(Message::Text(done_event(finals_sent, seg.total(), t0, reason).to_string())).await;
            close(&mut socket).await;
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `frames` VAD frames of a 440 Hz tone, as the PCM16 bytes a client sends
    fn tone(frames: usize) -> Vec<u8> {
        (0..frames * FRAME).flat_map(|i| (((i as f32 * 2.0 * std::f32::consts::PI * 440.0 / SR as f32).sin() * 0.3 * 32767.0) as i16).to_le_bytes()).collect()
    }

    fn quiet(frames: usize) -> Vec<u8> {
        vec![0u8; frames * FRAME * 2]
    }

    /// every cut the VAD makes of `bytes`, as (segment start, cut), fed in messages of `step` bytes
    fn cuts(seg: &mut Segmenter, bytes: &[u8], step: usize) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for m in bytes.chunks(step) {
            seg.push_i16le(m);
            while let Some(cut) = seg.advance() {
                let cut = cut.max(seg.seg_start + FRAME).min(seg.total());
                out.push((seg.seg_start, cut));
                seg.start_next(cut);
            }
        }
        out
    }

    #[test]
    fn a_pause_ends_the_segment_in_its_middle() {
        let mut audio = tone(50);
        audio.extend(quiet(40));
        let mut seg = Segmenter::new();
        // 35 silent frames after the speech are the pause; the cut is 17 frames before its end
        assert_eq!(cuts(&mut seg, &audio, 2 * PACKET), vec![(0, (50 + 35 - 17) * FRAME)]);
        assert!(!seg.speech_seen);
    }

    /// The shortest segment a pause can end: one voiced frame. It is 19 frames long, not one - the
    /// session loop no longer needs that, a segment of one frame is simply not decoded.
    #[test]
    fn the_shortest_segment_of_a_pause() {
        let mut audio = tone(1);
        audio.extend(quiet(40));
        let got = cuts(&mut Segmenter::new(), &audio, 2 * PACKET);
        assert_eq!(got, vec![(0, (1 + 35 - 17) * FRAME)]);
        assert!(got[0].1 > got[0].0 + FRAME);
    }

    #[test]
    fn speech_without_a_pause_is_cut_at_15_s() {
        let got = cuts(&mut Segmenter::new(), &tone(16 * 50), 2 * PACKET);
        assert_eq!(got.len(), 1);
        let (start, cut) = got[0];
        assert_eq!(start, 0);
        assert!(cut > 12 * SR && cut <= MAX_SEGMENT_S * SR + FRAME, "{cut}");
    }

    #[test]
    fn silence_makes_no_segment_and_its_start_slides() {
        let mut seg = Segmenter::new();
        assert!(cuts(&mut seg, &quiet(20 * 50), 2 * PACKET).is_empty());
        assert!(!seg.speech_seen && !seg.partial_due());
        assert!(seg.seg_start > 14 * SR, "{}", seg.seg_start);
    }

    /// One message with three utterances gives three segments, in order and without overlap - the
    /// same cuts as when the audio comes in packets of 100 ms.
    #[test]
    fn every_pause_of_a_long_message_is_found() {
        let mut audio = Vec::new();
        for _ in 0..3 {
            audio.extend(tone(50));
            audio.extend(quiet(50));
        }
        let whole = cuts(&mut Segmenter::new(), &audio, audio.len());
        assert_eq!(whole.len(), 3);
        assert!(whole.windows(2).all(|w| w[0].1 <= w[1].0 && w[0].0 < w[0].1));
        assert_eq!(whole, cuts(&mut Segmenter::new(), &audio, 2 * PACKET));
    }

    #[test]
    fn limits_from_the_flags() {
        let l = StreamLimits::new(60.0, 30.0);
        assert_eq!((l.idle, l.backlog), (Some(Duration::from_secs(60)), 30 * SR));
        let off = StreamLimits::new(0.0, 0.0);
        assert_eq!((off.idle, off.backlog), (None, PACKET)); // no idle limit; the backlog is one packet at least
    }
}
