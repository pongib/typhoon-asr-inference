//! The streaming endpoint end to end: a server process with a real checkpoint, and a WebSocket
//! client that sends tones and pauses (to the VAD a tone is speech; what the model makes of it does
//! not matter here). Checked: the events of a session come in segment order with `done` last and
//! the right count, a client that sends far faster than the engine decodes loses nothing, a silent
//! client is ended by the idle timeout (with the final of what it had said), a message over the
//! size limit ends the connection, /metrics counts the open sessions, and a server that is asked to
//! stop serves its sessions through the drain delay and then ends them properly.
//!
//! Needs exported weights: `models/typhoon-asr-realtime` (an offline checkpoint: sessions decoded
//! per segment through the worker pool) and `models/typhoon-asr-edge-streaming` (cache-aware
//! sessions on a thread of their own); for the other model family, `models/paxa-poopeyasr-50m`
//! (a PoopeyASR checkpoint as downloaded: its own stream on a thread of the session). A test is
//! skipped when its weights are absent.
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use tokio_tungstenite::tungstenite::Message;

const SR: usize = 16000;
const IDLE_S: u64 = 2;

struct Server {
    child: Child,
    port: u16,
    model: String,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn http_get(port: u16, path: &str) -> Option<(u16, String)> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(5))).ok()?;
    write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n").ok()?;
    let mut text = String::new();
    s.read_to_string(&mut text).ok()?;
    let status = text.split_whitespace().nth(1)?.parse().ok()?;
    Some((status, text.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default()))
}

/// A server with one model, an idle timeout of `IDLE_S` seconds and a backlog of one second of
/// audio, or `None` when the model's weights are not there.
fn serve(model: &str) -> Option<Server> {
    serve_with(model, &[])
}

fn serve_with(model: &str, more: &[&str]) -> Option<Server> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models").join(model);
    if !dir.join("model.safetensors").exists() {
        eprintln!("skipped: {} has no weights", dir.display());
        return None;
    }
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let child = Command::new(env!("CARGO_BIN_EXE_typhoon-asr-server"))
        .args(["--model", &format!("{model}={}", dir.display()), "--workers", "2", "--host", "127.0.0.1", "--port", &port.to_string()])
        .args(["--stream-idle-timeout", &IDLE_S.to_string(), "--stream-backlog", "1"])
        .args(more)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let server = Server { child, port, model: model.to_string() };
    let t0 = Instant::now();
    while http_get(port, "/healthz").map(|r| r.0) != Some(200) {
        assert!(t0.elapsed() < Duration::from_secs(120), "the server did not come up");
        std::thread::sleep(Duration::from_millis(200));
    }
    Some(server)
}

fn pcm(samples: impl Iterator<Item = f32>) -> Vec<u8> {
    samples.flat_map(|x| ((x * 32767.0) as i16).to_le_bytes()).collect()
}

fn tone(seconds: f32) -> Vec<u8> {
    pcm((0..(seconds * SR as f32) as usize).map(|i| (i as f32 * 2.0 * std::f32::consts::PI * 440.0 / SR as f32).sin() * 0.3))
}

fn quiet(seconds: f32) -> Vec<u8> {
    vec![0u8; (seconds * SR as f32) as usize * 2]
}

enum Send {
    /// audio, in messages of this many bytes
    Audio(Vec<u8>, usize),
    End,
    /// nothing, for this long
    Wait(Duration),
}

/// One session: send `script` as fast as the socket takes it, collect every event until the server
/// closes the connection (or `patience` runs out, which fails the test).
async fn session(server: &Server, script: Vec<Send>, patience: Duration) -> Vec<Value> {
    let url = format!("ws://127.0.0.1:{}/v1/stream?model={}", server.port, server.model);
    let (ws, _) = tokio_tungstenite::connect_async(&url).await.expect("upgrade");
    let (mut tx, mut rx) = ws.split();
    let sender = async move {
        for step in script {
            match step {
                Send::Audio(bytes, size) => {
                    for m in bytes.chunks(size) {
                        if tx.send(Message::Binary(m.to_vec())).await.is_err() {
                            return tx;
                        }
                    }
                }
                Send::End => {
                    let _ = tx.send(Message::Text(r#"{"type":"end"}"#.to_string())).await;
                }
                Send::Wait(d) => tokio::time::sleep(d).await,
            }
        }
        tx // kept open: the server ends the session
    };
    let receiver = async move {
        let mut events = Vec::new();
        while let Some(Ok(m)) = rx.next().await {
            match m {
                Message::Text(t) => events.push(serde_json::from_str::<Value>(&t).expect("an event is JSON")),
                Message::Close(_) => break,
                _ => {}
            }
        }
        events
    };
    // the session is over when the server closes; a script that is still waiting then is dropped
    let sending = tokio::spawn(sender);
    let events = tokio::time::timeout(patience, receiver).await.expect("the session did not end in time");
    sending.abort();
    events
}

/// What every session owes its client: `ready` first; events in segment order, nothing of a segment
/// after its final; `done` last, once, counting the finals. Returns the segments of the finals.
fn finals_in_order(events: &[Value]) -> Vec<u64> {
    assert_eq!(events.first().map(|e| e["type"].as_str()), Some(Some("ready")), "{events:?}");
    let dones: Vec<usize> = events.iter().enumerate().filter(|(_, e)| e["type"] == "done").map(|(i, _)| i).collect();
    assert_eq!(dones, vec![events.len() - 1], "`done` once and last: {events:?}");
    let mut finals = Vec::new();
    let mut last: Option<(u64, bool)> = None; // the segment of the last event, and whether that was its final
    for e in events.iter().filter(|e| e["type"] == "partial" || e["type"] == "final") {
        let (seg, is_final) = (e["segment"].as_u64().unwrap(), e["type"] == "final");
        if let Some((s, f)) = last {
            assert!(seg > s || (seg == s && !f), "segment {seg} after segment {s} (final: {f}): {events:?}");
        }
        last = Some((seg, is_final));
        if is_final {
            finals.push(seg);
        }
    }
    assert_eq!(events.last().unwrap()["segments"].as_u64(), Some(finals.len() as u64), "{events:?}");
    finals
}

fn stream_sessions(server: &Server) -> u64 {
    let (status, body) = http_get(server.port, "/metrics").expect("/metrics");
    assert_eq!(status, 200);
    body.lines().find_map(|l| l.strip_prefix("asr_stream_sessions ")).expect("asr_stream_sessions").trim().parse().unwrap()
}

async fn every_scenario(model: &str) {
    let Some(server) = serve(model) else { return };
    let long = Duration::from_secs(120);

    // two utterances and the end message
    let mut talk = tone(1.0);
    talk.extend(quiet(1.0));
    talk.extend(tone(1.0));
    talk.extend(quiet(1.0));
    let events = session(&server, vec![Send::Audio(talk.clone(), 3200), Send::End], long).await;
    assert_eq!(finals_in_order(&events), vec![0, 1], "{model}: two utterances");
    assert_eq!(events.last().unwrap()["audio_s"].as_f64(), Some(4.0));
    assert!(events.last().unwrap().get("reason").is_none());

    // the same audio in one message: the same segments
    let events = session(&server, vec![Send::Audio(talk.clone(), talk.len()), Send::End], long).await;
    assert_eq!(finals_in_order(&events), vec![0, 1], "{model}: two utterances in one message");

    // a client far faster than the engine: 80 s of audio at once against a backlog of 1 s
    let mut much = Vec::new();
    for _ in 0..40 {
        much.extend(tone(1.0));
        much.extend(quiet(1.0));
    }
    let t0 = Instant::now();
    let events = session(&server, vec![Send::Audio(much, 3200), Send::End], long).await;
    assert_eq!(finals_in_order(&events), (0..40).collect::<Vec<u64>>(), "{model}: 40 utterances at once");
    assert_eq!(events.last().unwrap()["audio_s"].as_f64(), Some(80.0), "{model}: every sample was taken");
    eprintln!("{model}: 80 s of audio at once took {:.1} s", t0.elapsed().as_secs_f64());

    // eight such clients at the same time
    let clients = (0..8).map(|_| {
        let mut ten = Vec::new();
        for _ in 0..10 {
            ten.extend(tone(1.0));
            ten.extend(quiet(1.0));
        }
        session(&server, vec![Send::Audio(ten, 3200), Send::End], long)
    });
    for events in futures_util::future::join_all(clients).await {
        assert_eq!(finals_in_order(&events), (0..10).collect::<Vec<u64>>(), "{model}: eight clients at once");
        assert_eq!(events.last().unwrap()["audio_s"].as_f64(), Some(20.0));
    }

    // nothing but the end message
    let events = session(&server, vec![Send::End], long).await;
    assert!(finals_in_order(&events).is_empty());

    // a client that connects and says nothing is ended by the idle timeout
    let t0 = Instant::now();
    let events = session(&server, vec![Send::Wait(Duration::from_secs(IDLE_S + 30))], Duration::from_secs(IDLE_S + 20)).await;
    assert!(finals_in_order(&events).is_empty());
    assert_eq!(events.last().unwrap()["reason"], "idle", "{model}: {events:?}");
    assert!(t0.elapsed() >= Duration::from_secs(IDLE_S), "{model}: ended before the idle time");

    // one that speaks and then goes silent gets the final of what it said, then the same
    let events = session(&server, vec![Send::Audio(tone(1.0), 3200), Send::Wait(Duration::from_secs(IDLE_S + 30))], Duration::from_secs(IDLE_S + 20)).await;
    assert_eq!(finals_in_order(&events), vec![0], "{model}: the open segment of an idle client");
    assert_eq!(events.last().unwrap()["reason"], "idle");

    // packets that keep coming are not idleness, however long the session
    let slow: Vec<Send> = (0..(2 * IDLE_S + 1) * 2).flat_map(|_| [Send::Audio(quiet(0.1), 3200), Send::Wait(Duration::from_millis(400))]).chain([Send::End]).collect();
    let events = session(&server, slow, long).await;
    assert!(finals_in_order(&events).is_empty());
    assert!(events.last().unwrap().get("reason").is_none(), "{model}: a client that keeps sending was ended as idle");

    // a message over the size limit ends the connection, and no session is left behind
    let events = session(&server, vec![Send::Audio(vec![0u8; (1 << 20) + 2], (1 << 20) + 2), Send::Wait(Duration::from_secs(30))], Duration::from_secs(20)).await;
    assert!(events.iter().all(|e| e["type"] != "final"), "{model}: {events:?}");

    // /metrics counts a session while it is open
    assert_eq!(stream_sessions(&server), 0, "{model}: sessions left open");
    let url = format!("ws://127.0.0.1:{}/v1/stream?model={}", server.port, server.model);
    let (mut ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
    let _ready = ws.next().await;
    assert_eq!(stream_sessions(&server), 1);
    drop(ws);
    let t0 = Instant::now();
    while stream_sessions(&server) != 0 {
        assert!(t0.elapsed() < Duration::from_secs(10), "{model}: the session of a client that left is still counted");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// Asked to stop, the server goes on for its drain delay - the sessions that are open keep
/// running and a new one can still be opened - and then ends every session the way the idle time
/// does: the final of the open segment, `done` with `"reason":"shutdown"` and a close. It does so
/// for clients that are in the middle of a sentence and go on sending: what they send after the
/// server's last word must not cost them that word (a socket closed with unread data in it is
/// reset, and a reset takes the frames that were on their way with it). The process exits once
/// the sessions have ended.
async fn sessions_end_when_the_server_stops(model: &str) {
    const TALKERS: usize = 8;
    // shorter than the idle time of the test server, so that a quiet session lives through it
    const DRAIN: Duration = Duration::from_millis(1500);
    let Some(mut server) = serve_with(model, &["--drain-delay", "1.5"]) else { return };
    let url = format!("ws://127.0.0.1:{}/v1/stream?model={}", server.port, server.model);
    let mut talkers = Vec::new();
    for _ in 0..TALKERS {
        let (ws, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
        let (mut sink, stream) = ws.split();
        // 20 ms of speech every 10 ms, until the connection is gone
        let sender = tokio::spawn(async move {
            let packet = tone(0.02);
            while sink.send(Message::Binary(packet.clone())).await.is_ok() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        });
        talkers.push((stream, sender));
    }
    tokio::time::sleep(Duration::from_millis(1500)).await;
    // a session that has said nothing yet
    let (mut silent, _) = tokio_tungstenite::connect_async(&url).await.unwrap();
    let t0 = Instant::now();
    assert!(Command::new("kill").args(["-TERM", &server.child.id().to_string()]).status().unwrap().success());

    // draining: not ready any more, and a session opened now is served like any other
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(http_get(server.port, "/healthz").map(|r| r.0), Some(503), "{model}");
    let (mut late, _) = tokio_tungstenite::connect_async(&url).await.unwrap_or_else(|e| panic!("{model}: no session while draining: {e}"));
    for m in tone(0.5).chunks(3200).chain(quiet(1.0).chunks(3200)) {
        late.send(Message::Binary(m.to_vec())).await.unwrap();
    }
    let mut late_events = Vec::new();
    while let Ok(Some(Ok(m))) = tokio::time::timeout(Duration::from_secs(30), late.next()).await {
        if let Message::Text(t) = m {
            late_events.push(serde_json::from_str::<Value>(&t).unwrap());
            if late_events.last().unwrap()["type"] == "final" {
                break;
            }
        }
    }
    assert_eq!(late_events.last().map(|e| e["type"].as_str()), Some(Some("final")), "{model}: a session opened while draining: {late_events:?}");
    assert!(t0.elapsed() < DRAIN, "{model}: the final of the late session came after the drain");

    for (i, (mut stream, sender)) in talkers.into_iter().enumerate() {
        let mut events = Vec::new();
        let mut closed = false;
        while let Ok(Some(Ok(m))) = tokio::time::timeout(Duration::from_secs(30), stream.next()).await {
            match m {
                Message::Text(t) => events.push(serde_json::from_str::<Value>(&t).unwrap()),
                Message::Close(_) => {
                    closed = true;
                    break;
                }
                _ => {}
            }
        }
        sender.abort();
        let tail: Vec<&Value> = events.iter().rev().take(3).rev().collect();
        assert_eq!(finals_in_order(&events), vec![0], "{model}, talker {i}: {tail:?}");
        assert_eq!(events.last().unwrap()["reason"], "shutdown", "{model}, talker {i}: {tail:?}");
        assert!(closed, "{model}, talker {i}: no close frame after {tail:?}");
        assert!(t0.elapsed() >= DRAIN, "{model}, talker {i}: ended {:?} after the signal, before the drain delay was over", t0.elapsed());
    }
    assert!(t0.elapsed() < DRAIN + Duration::from_secs(3), "{model}: the sessions ended {:?} after the signal", t0.elapsed());
    // the silent session ends without a final, the late one with the one it has
    let mut silent_events = Vec::new();
    for (ws, events) in [(&mut silent, &mut silent_events), (&mut late, &mut late_events)] {
        while let Ok(Some(Ok(m))) = tokio::time::timeout(Duration::from_secs(30), ws.next()).await {
            if let Message::Text(t) = m {
                events.push(serde_json::from_str::<Value>(&t).unwrap());
            }
        }
        assert_eq!(events.last().unwrap()["reason"], "shutdown", "{model}: {events:?}");
    }
    assert!(finals_in_order(&silent_events).is_empty(), "{model}, the silent session: {silent_events:?}");
    assert_eq!(finals_in_order(&late_events), vec![0], "{model}, the session opened while draining: {late_events:?}");
    // the listener is closed (or, for an instant, still answers 503): no session any more
    assert!(tokio_tungstenite::connect_async(&url).await.is_err(), "{model}: a session was opened on a server that has stopped");
    let t1 = Instant::now();
    loop {
        if let Some(status) = server.child.try_wait().unwrap() {
            assert!(status.success(), "{model}: {status}");
            break;
        }
        assert!(t1.elapsed() < Duration::from_secs(15), "{model}: the server is still running after its drain");
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

/// `POST path` with a body: the status and the answer's body.
fn http_post(port: u16, path: &str, body: &[u8]) -> Option<(u16, String)> {
    let mut s = TcpStream::connect(("127.0.0.1", port)).ok()?;
    s.set_read_timeout(Some(Duration::from_secs(60))).ok()?;
    write!(s, "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: audio/wav\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).ok()?;
    s.write_all(body).ok()?;
    let mut text = String::new();
    s.read_to_string(&mut text).ok()?;
    let status = text.split_whitespace().nth(1)?.parse().ok()?;
    Some((status, text.split_once("\r\n\r\n").map(|x| x.1.to_string()).unwrap_or_default()))
}

/// 16 kHz mono PCM16 samples as a wav file
fn wav(pcm: &[u8]) -> Vec<u8> {
    let mut w = Vec::with_capacity(44 + pcm.len());
    w.extend_from_slice(b"RIFF");
    w.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
    w.extend_from_slice(b"WAVEfmt ");
    for v in [16u32, 0x0001_0001, SR as u32, 2 * SR as u32, 0x0010_0002] {
        w.extend_from_slice(&v.to_le_bytes()); // fmt size; PCM, mono; rate; bytes per second; block align 2, 16 bits
    }
    w.extend_from_slice(b"data");
    w.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    w.extend_from_slice(pcm);
    w
}

/// A request may carry `--max-audio` seconds (and a second of slack) and no more: the encoder attends over the whole
/// utterance, so a long file costs far more than its length, in time and in memory. A longer one
/// is refused with 413 and a message that says what to do, and the server goes on.
#[test]
fn a_request_over_the_audio_limit_is_refused() {
    let Some(server) = serve_with("typhoon-asr-realtime", &["--max-audio", "2"]) else { return };
    let (status, body) = http_post(server.port, "/v1/transcribe", &wav(&tone(1.5))).expect("an answer");
    assert_eq!(status, 200, "{body}");
    let (status, body) = http_post(server.port, "/v1/transcribe", &wav(&tone(3.5))).expect("an answer");
    assert_eq!(status, 413, "{body}");
    assert!(body.contains("longer than 2 s") && body.contains("/v1/stream"), "{body}");
    // a file that is the limit and a little more (a container's padding) is still taken
    let (status, body) = http_post(server.port, "/v1/transcribe", &wav(&tone(2.5))).expect("an answer");
    assert_eq!(status, 200, "within the second of slack: {body}");
}

/// One request on a connection that is kept open: the status and the header lines, lower-cased.
fn keep_alive_get(s: &mut TcpStream, path: &str) -> Option<(u16, String)> {
    write!(s, "GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n").ok()?;
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        if s.read(&mut byte).ok()? == 0 {
            return None;
        }
        head.push(byte[0]);
    }
    let head = String::from_utf8_lossy(&head).to_lowercase();
    let length: usize = head.lines().find_map(|l| l.strip_prefix("content-length:")).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    let mut body = vec![0u8; length];
    s.read_exact(&mut body).ok()?;
    Some((head.split_whitespace().nth(1)?.parse().ok()?, head))
}

/// A server that drains hands its keep-alive connections back: before the signal a connection
/// serves request after request; after it, the answer says `connection: close` and the server
/// closes - so the client's next request opens a new connection, which a load balancer sends
/// elsewhere, instead of meeting the listener as it closes.
#[test]
fn a_draining_server_closes_its_keep_alive_connections() {
    let Some(server) = serve_with("typhoon-asr-realtime", &["--drain-delay", "2"]) else { return };
    let mut conn = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    conn.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    for _ in 0..2 {
        let (status, head) = keep_alive_get(&mut conn, "/livez").expect("an answer on the kept connection");
        assert_eq!(status, 200);
        assert!(!head.contains("connection: close"), "{head}");
    }
    assert!(Command::new("kill").args(["-TERM", &server.child.id().to_string()]).status().unwrap().success());
    std::thread::sleep(Duration::from_millis(300));
    let (status, head) = keep_alive_get(&mut conn, "/livez").expect("the kept connection is still served while draining");
    assert_eq!(status, 200);
    assert!(head.contains("connection: close"), "{head}");
    assert!(keep_alive_get(&mut conn, "/livez").is_none(), "the server kept the connection open after `connection: close`");
    // a new connection is served the same way for as long as the listener is open
    let mut fresh = TcpStream::connect(("127.0.0.1", server.port)).unwrap();
    fresh.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    let (status, head) = keep_alive_get(&mut fresh, "/v1/models").expect("a new connection while draining");
    assert_eq!(status, 200);
    assert!(head.contains("connection: close"), "{head}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sessions_of_an_offline_checkpoint() {
    every_scenario("typhoon-asr-realtime").await;
    sessions_end_when_the_server_stops("typhoon-asr-realtime").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sessions_of_a_cache_aware_checkpoint() {
    every_scenario("typhoon-asr-edge-streaming").await;
    sessions_end_when_the_server_stops("typhoon-asr-edge-streaming").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sessions_of_a_poopey_checkpoint() {
    every_scenario("paxa-poopeyasr-50m").await;
    sessions_end_when_the_server_stops("paxa-poopeyasr-50m").await;
}

/// A PoopeyASR checkpoint answers the request endpoints through the same queue and workers, in
/// its own shape (syllables with their times), and takes `keywords` as its word boost.
#[test]
fn a_poopey_checkpoint_answers_requests() {
    let Some(server) = serve_with("paxa-poopeyasr-50m", &["--max-audio", "40"]) else { return };
    let (status, body) = http_get(server.port, "/v1/models").expect("/v1/models");
    assert_eq!(status, 200);
    let models: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(models["default"], "paxa-poopeyasr-50m", "{models}");
    assert_eq!(models["info"]["paxa-poopeyasr-50m"]["family"], "poopeyasr", "{models}");
    // a tone is no speech: what matters is the shape of the answer
    let (status, body) = http_post(server.port, "/v1/transcribe", &wav(&tone(1.5))).expect("an answer");
    assert_eq!(status, 200, "{body}");
    let answer: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(answer["model"], "paxa-poopeyasr-50m");
    assert_eq!(answer["audio_seconds"].as_f64(), Some(1.5));
    assert!(answer["text"].is_string() && answer["syllables"].is_array() && answer["timestamps"]["word"].is_array(), "{answer}");
    assert!(answer.get("keywords").is_none(), "no list was sent: {answer}");
    // boost words: those found are listed, a word the model cannot write is named
    let (status, body) = http_post(server.port, "/v1/transcribe?keywords=B2B,hello&boost_score=3", &wav(&tone(1.5))).expect("an answer");
    assert_eq!(status, 200, "{body}");
    let answer: Value = serde_json::from_str(&body).unwrap();
    assert!(answer["keywords"].is_array(), "{answer}");
    assert_eq!(answer["keywords_left_out"], serde_json::json!(["B2B"]), "{answer}");
    let (status, body) = http_post(server.port, "/v1/transcribe?keywords=hello&boost_score=much", &wav(&tone(1.5))).expect("an answer");
    assert_eq!(status, 400, "{body}");
    // a recording longer than the model's 30 s is read in pieces; one over the server's limit is refused
    let (status, body) = http_post(server.port, "/v1/transcribe", &wav(&tone(35.0))).expect("an answer");
    assert_eq!(status, 200, "{body}");
    let (status, body) = http_post(server.port, "/v1/transcribe", &wav(&tone(45.0))).expect("an answer");
    assert_eq!(status, 413, "{body}");
}
