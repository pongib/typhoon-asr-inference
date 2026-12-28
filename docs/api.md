# The server and its API

```bash
engine/target/release/typhoon-asr-server --models-dir models --workers 4 --port 8080
```

One process, any number of models. A request runs on one worker thread with the engine
single-threaded inside it, `--workers` requests run at once, and every worker can serve every
model. The server answers on `0.0.0.0:8080` unless `--host` / `--port` say otherwise, with CORS open
for browsers.

## Starting it

| flag | meaning |
|---|---|
| `--models-dir DIR` | load every sub-directory of `DIR` that holds `config.json` + `model.safetensors`; the directory name is the model name |
| `--model NAME=DIR` | load one model (repeatable; a bare `DIR` takes its last path component as the name) |
| `--default-model NAME` | the model a request without `model` gets (default: the first one loaded) |
| `--workers N` | requests decoded at once (default 8). One per vCPU for the lowest latency; one per physical core together with `--batch` for the most requests per minute |
| `--batch N` | a worker that finds requests waiting takes its share of them, up to N, and runs those of one model through the engine together (default 1 = off) |
| `--batch-seconds S` | the audio one batch may hold (default 30); a longer request runs alone |
| `--api-key KEY` | require a key; also read from the environment variable `TYPHOON_API_KEY` |
| `--session-ttl S` | lifetime of the tokens `POST /v1/session` mints (default 900) |
| `--ffmpeg PATH` | the ffmpeg binary used for input that is not 16 kHz PCM wav (default `ffmpeg`) |
| `--drain-delay S` | after SIGTERM, keep serving for S seconds while `/healthz` already answers 503, then finish the requests in flight and exit (default 0: stop accepting at once and finish what is in flight) |
| `--max-audio S` | the longest audio one request may carry (default 300 s; 0 = no limit); a longer one is answered with 413. See [the limits of a request](#the-limits-of-a-request) |
| `--stream-idle-timeout S` | end a streaming session whose client has sent nothing for S seconds, as if the client had said end (default 60; 0 = never) |
| `--stream-backlog S` | the audio a streaming session may hold that is not decoded yet; past it the server stops reading the session's socket until the engine has caught up (default 30) |
| `--drain-streams S` | when the drain delay is over, every streaming session is ended with the final of its open segment and `done`; a session that is still finishing is waited for up to S seconds (default 10) |
| `--samples DIR` | serve `DIR` at `/samples/`; the test page offers the clips its `index.json` lists |
| `--patch [SPEC]`, `--beam SPEC`, `--loop-guard`, `--kws-pipeline verified\|card` | decoding and keyword options of hybrid checkpoints, see [models.md](models.md) and [keyword-boosting.md](keyword-boosting.md) |
| `--att-context L,R` | the attention context of streaming checkpoints trained with several, e.g. `70,6` for 0.48 s of look-ahead ([models.md](models.md#several-look-aheads-in-one-checkpoint)) |
| `--precision P` | the arithmetic of the linear layers of every model: `auto` (the default: bf16 with AMX, else f32), `f32`, or `int8`, which is faster and writes one transcript in eight or so differently ([performance.md](performance.md#in-8-bits)); `/v1/models` shows what a model runs on |

At start-up the server loads the models, warms every worker with every model, and prints one line
per model with the backend it picked (`amx-bf16`, `f32 (packed AVX-512)` or `f32 (packed AVX2)`,
`f32 (Accelerate)`, `f32 (gemm crate)`).

### Batching

Requests only wait while every worker is busy, so `--batch` changes nothing below saturation. Once a
backlog builds, a free worker takes its share of the queue (queue length / workers, at most N − 1
besides its own) and stacks those utterances into one pass: every linear layer reads its weights
once for the whole batch. A row of a matrix product does not depend on the other rows, so each
answer is bit for bit what the request would get alone. On an 8-vCPU machine `--workers 4 --batch 8`
raised the ceiling of the 33M model from 17,600 to 18,700 requests per minute and that of the 115M
model from 7,500 to 10,100 ([performance.md](performance.md)).

## Authentication

Without `--api-key` the API is open. With it, every transcription route needs
`Authorization: Bearer <key>` or `?key=<key>`. A browser should not hold the master key: a backend
calls `POST /v1/session` with it and hands the page the short-lived token, which works as `key`
until it expires.

```bash
curl -s -X POST -H "Authorization: Bearer $KEY" localhost:8080/v1/session
# {"token": "5f0c…", "expires_in": 900}
```

`/healthz`, `/livez`, `/metrics`, `/v1/models` and the test page are not protected.

## POST /v1/transcribe

The body is the audio — `Content-Type: audio/wav` or `application/octet-stream` — or a
`multipart/form-data` request with a `file` field. 16 kHz PCM16 wav (mono, or several channels,
which are averaged) is used as it is; anything else goes through ffmpeg. Up to 64 MB per request.

| parameter | where | meaning |
|---|---|---|
| `model` | query or form field | which model (default: the server's default model) |
| `include_timestamps` | query or form field | `true` adds `timestamps.word` |
| `keywords`, `tau` | query or form field | keyword boosting, hybrid checkpoints only ([keyword-boosting.md](keyword-boosting.md)) |
| `keywords`, `boost_score` | query or form field | PoopeyASR models: the model's word boost ([poopeyasr.md](poopeyasr.md)) |

```bash
curl -s --data-binary @clip.wav 'localhost:8080/v1/transcribe?model=typhoon-asr-edge'
```

```json
{
  "text": "มันมาทางซ้ายแล้วก็พุ่งไปทางฝั่งขวามือข้างหน้ารถเขาว่า",
  "model": "typhoon-asr-edge",
  "audio_seconds": 4.4001875,
  "n_tokens": 19,
  "timing_ms": {"queue": 0.01, "decode_wav": 0.04, "features": 0.9, "encoder": 14.2,
                "decoder": 6.6, "keywords": 0.0, "total": 21.8}
}
```

`timing_ms.queue` is the wait for a free worker and `total` includes it; the other entries are the
stages inside the engine. With `include_timestamps=true`:

```json
"timestamps": {"word": [{"text": "มันมาทางซ้ายแล้วก็พุ่งไปทาง", "start": 0.16, "end": 1.84},
                        {"text": "ฝั่งขวามือข้างหน้ารถเขาว่า", "start": 2.24, "end": 3.76}]}
```

Thai is written without spaces, so a "word" here is a subtitle-sized run: a new one starts at a
SentencePiece word boundary, after a pause of more than 0.48 s, or once the current one is 2 s
long. Times come from the frames the transducer emitted the tokens on (80 ms resolution).

A PoopeyASR model answers with the same fields and adds `syllables` (the model's syllables with
their times) and `timestamps.word`; a recording longer than the model's 30 s is read in pieces.
[poopeyasr.md](poopeyasr.md) has its answer in full.

Errors are JSON with the same message under `error` and `detail`: 400 for audio that cannot be
decoded or a bad parameter, 401 for a missing or wrong key, 404 for an unknown model, 413 for a
request over one of the limits below.

### The limits of a request

- **Audio: `--max-audio` seconds, 300 by default.** The encoder attends over the whole utterance,
  so a request costs more than the length of its audio suggests, in time and in memory. On one
  Emerald Rapids core (a worker thread of a 4-vCPU pod) the 33M model took 0.5 s for one minute
  of audio, 1.9 s for two, 12 s for five and 53 s for ten; the 115M model 1.3, 4.5, 28 and 120 s. A
  30-minute file was still being decoded after ten minutes, with more than 2 GB of memory to
  itself, and a second one on the same pod had it killed for its memory. Split a long recording
  into segments on the client, or stream it over `/v1/stream`, which segments at pauses. A
  second of slack is allowed, so a recording of exactly the limit passes with its container's
  padding; audio that goes through ffmpeg is decoded two seconds past the limit and no further.
- **Body: 64 MiB.**

## POST /v1/audio/transcriptions

The OpenAI shape, so a client library pointed at this server with `base_url` works unchanged:
`multipart/form-data` with `file` and `model`.

```bash
curl -s -F file=@talk.mp3 -F model=typhoon-asr-edge localhost:8080/v1/audio/transcriptions
```

```json
{
  "text": "มันมาทางซ้ายแล้วก็พุ่งไปทางฝั่งขวามือข้างหน้ารถเขาว่า",
  "model": "typhoon-asr-edge",
  "usage": {"type": "duration", "seconds": 4, "input_tokens": 55, "output_tokens": 19, "total_tokens": 74},
  "timestamps": {"word": [{"text": "มันมาทางซ้ายแล้วก็พุ่งไปทาง", "start": 0.16, "end": 1.84},
                          {"text": "ฝั่งขวามือข้างหน้ารถเขาว่า", "start": 2.24, "end": 3.76}]},
  "timing_ms": {"queue": 0.01, "decode_wav": 0.04, "features": 0.7, "encoder": 12.8,
                "decoder": 5.3, "keywords": 0.0, "total": 18.9}
}
```

`timestamps.word` is always present on this route. `usage` carries the duration in OpenAI's form
and token counts for gateways that meter by tokens: input tokens are encoder frames (12.5 per
second of audio), output tokens are text tokens. For a hybrid checkpoint the `prompt` field is read
as a keyword list when `keywords` is absent, split on commas, newlines and spaces; for other models
it is ignored. `response_format` and the other OpenAI fields are not interpreted — the answer is
always this JSON.

## GET /v1/stream (WebSocket)

`ws://host/v1/stream?model=NAME&key=KEY` (plus `keywords`, `tau` for a hybrid checkpoint). The
client sends binary messages of 16 kHz mono PCM16 samples — any size, about 100 ms each is a good
choice — and may send the text message `{"type":"end"}` when it is done. The server sends JSON
events:

```json
{"type": "ready"}
{"type": "partial", "segment": 0, "text": "มันมาทางซ้าย", "start_s": 0.0, "end_s": 1.4, "decode_ms": 21.3}
{"type": "final",   "segment": 0, "text": "มันมาทางซ้ายแล้วก็พุ่งไปทางฝั่งขวามือข้างหน้ารถเขา", "start_s": 0.0, "end_s": 4.4, "decode_ms": 71.0}
{"type": "done", "segments": 1, "audio_s": 4.4}
```

An energy-based voice activity detector splits the audio into segments: a segment closes after
700 ms of silence, or at 15 s (cut at the quietest moment of its last 3 s). What happens inside a
segment depends on the checkpoint:

- **Offline (full-context) checkpoints**, which the two public ones are: the open segment is decoded
  again from its start after every 480 ms of new audio and sent as `partial`; the text of a partial
  may still change. When the segment closes, its last decode is the `final`.
- **Cache-aware streaming checkpoints**: the audio runs through the encoder chunk by chunk as it
  arrives and the new tokens of every chunk come back as a `partial` with `"stable": true` — text
  that has been sent never changes. The `final` adds the last partial chunk and, with a keyword
  list, the boosted text of the segment.

- **PoopeyASR models**: the audio runs through the model's own stream in chunks of 640 ms. A
  `partial` has the syllables that are final and then the newest ones on their first reading;
  `settled` counts the leading characters that will not change. The `final` adds the segment's
  `syllables` ([poopeyasr.md](poopeyasr.md)).

The events are the same in every case, so a client need not know which kind of model it talks to.
`engine/tools/asr_client.py --stream-file clip.wav` (or `--stream-mic`) is a small reference client
and `GET /` is a browser one.

What a session can count on, and what it is held to:

- Events arrive in segment order, nothing of a segment follows its `final`, and `done` is the last
  event; its `segments` is the number of finals that were sent and its `audio_s` the audio the
  session took. After `done` the server sends a WebSocket close frame and waits up to three
  seconds for the client's, so the last events arrive even when the client is still sending.
- **Idle time.** A client that sends nothing for `--stream-idle-timeout` seconds (60 by default)
  is taken to have said end: the open segment gets its `final`, and `done` carries
  `"reason": "idle"`. Any message counts as a sign of life, a WebSocket ping too — a client that
  pauses its audio for longer should keep pinging, or send silence.
- **Speed.** A session holds at most `--stream-backlog` seconds of audio that is not decoded yet
  (30 by default). A client that sends faster than the engine decodes — a file pushed through at
  once — is not cut off and loses nothing: the server stops reading its socket until the engine
  has caught up, and TCP makes the client wait.
- **Size.** One message is at most 1 MiB, about 32 s of audio; a longer one ends the connection.
- **Shutdown.** A session lives in the process it was opened in. A server that is asked to stop
  goes on for `--drain-delay` seconds, sessions included, and then ends every session the way the
  idle time does: the open segment gets its `final`, `done` carries `"reason": "shutdown"`, and
  the connection is closed properly. Audio sent after that moment is not transcribed: a client
  that wants to go on connects again and resumes from `audio_s`. Behind a load balancer the new
  connection lands on another instance, because the balancer has had the drain delay to stop
  routing to this one.

## GET /v1/models

```json
{
  "models": ["typhoon-asr-edge", "typhoon-asr-realtime"],
  "default": "typhoon-asr-edge",
  "backend": "amx-bf16 (152 linears)",
  "info": {
    "typhoon-asr-edge": {
      "decoder": "tdt", "heads": ["transducer", "ctc"], "params_m": 33.1,
      "d_model": 256, "n_layers": 16, "n_heads": 4, "vocab_size": 2048,
      "durations": [0, 1, 2, 3, 4], "keyword_boosting": true, "normalize": "per_feature"
    },
    "typhoon-asr-realtime": {
      "decoder": "rnnt", "heads": ["transducer"], "params_m": 115.4,
      "d_model": 512, "n_layers": 17, "n_heads": 8, "vocab_size": 2048,
      "durations": [], "keyword_boosting": false, "normalize": "per_feature"
    }
  }
}
```

`default` is the model a request without `model` gets, and `backend` the numeric path of that
model. `decoder` is `rnnt` or `tdt`; a hybrid checkpoint lists `ctc` among its `heads` and has
`keyword_boosting: true`; a cache-aware streaming checkpoint also has a `streaming` object with its
look-ahead and chunk length.

## Health and metrics

| route | answer |
|---|---|
| `GET /healthz` | `{"status": "ok", "workers": 4, "batch": 1, "models": [...], "served": 1234, "inflight": 2}`; 503 with `"status": "draining"` once the shutdown signal has arrived. Use it as the readiness probe |
| `GET /livez` | 200 `ok` while the process is up, also while draining. Use it as the liveness probe |
| `GET /metrics` | Prometheus text: `asr_inflight` (requests queued or being decoded — the signal to autoscale on), `asr_served_total`, `asr_workers`, `asr_stream_sessions` (streaming sessions open right now), `asr_draining` |

On SIGTERM (or ctrl-c) the server turns `/healthz` to 503 at once, keeps accepting requests for
`--drain-delay` seconds so that a load balancer has time to stop sending them — answering each
with `Connection: close`, so that keep-alive clients move to a new connection — then closes the
listener, finishes the requests in flight, ends the streaming sessions and exits.
[deployment.md](deployment.md) says how to choose the delay.

## The test page

`GET /` is a single self-contained page (its interface is in Thai): record from the microphone or
drop a file, pick a model, stream live over the WebSocket, and — for a hybrid checkpoint — type a
keyword list and see the transcript with and without it, the spots on the waveform and the time
each stage took. With `--samples DIR` it also offers the clips listed in `DIR/index.json`
(`engine/tools/make_demo_samples.py` builds such a directory from thai-contextasr-bench;
`engine/tools/demo.sh` does all of it in one step). The page loads one web font from Google Fonts
and falls back to system fonts without network access; everything else is served by the engine.

## Clients

```bash
python engine/tools/asr_client.py --url http://localhost:8080 clip.wav talk.mp3      # files (converted locally)
python engine/tools/asr_client.py --url http://localhost:8080 --mic 5                # 5 s from the microphone
uv run --with websockets python engine/tools/asr_client.py --url http://localhost:8080 --stream-file clip.wav
python engine/tools/loadtest.py --url http://localhost:8080/v1/transcribe \
    --manifest data/gs2_bench/manifest.jsonl --concurrency 8 --requests 800          # needs aiohttp
```

With the OpenAI Python client:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="unused-or-your-key")
print(client.audio.transcriptions.create(model="typhoon-asr-edge", file=open("clip.wav", "rb")).text)
```
