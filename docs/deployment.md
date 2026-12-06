# Deploying the server

## A container image

[`engine/deploy/Dockerfile`](../engine/deploy/Dockerfile) builds the server and the command line
into a Debian image with ffmpeg, so any audio container and sample rate is accepted.

```bash
# models baked in: every directory under models/ that has been exported
docker build -f engine/deploy/Dockerfile -t typhoon-asr-server .
docker run --rm -p 8080:8080 -e TYPHOON_API_KEY=change-me typhoon-asr-server --workers 4

# or a server-only image with the models on the host
docker build -f engine/deploy/Dockerfile --build-arg MODELS=engine/deploy/no_models -t typhoon-asr-server .
docker run --rm -p 8080:8080 -v "$PWD/models:/models" typhoon-asr-server --workers 4
```

The entrypoint is `typhoon-asr-server --port 8080 --models-dir /models`; whatever follows the
image name is appended (`--workers`, `--batch`, `--default-model`, …). With the models on the host,
adding a checkpoint is copying its exported directory and restarting the container.

**Which CPUs the image runs on.** By default it is compiled for Sapphire Rapids
(`target-cpu=sapphirerapids`): it needs a CPU with AVX-512, uses AMX where the CPU has it and falls
back to the f32 path where it does not. The setting is about where the image runs, not where it
is built: the build works on any x86-64 or arm64 machine, also one without AVX-512. For anything
else pass `--build-arg TARGET_CPU=…`:

| `TARGET_CPU` | runs on | notes |
|---|---|---|
| `sapphirerapids` (default) | Intel Sapphire / Emerald / Granite Rapids; other AVX-512 CPUs on the f32 path | the fastest build for AMX machines |
| `x86-64-v3` | any x86-64 CPU with AVX2 | AMX and AVX-512 are still detected and used at run time; on Sapphire Rapids this build was 8 % slower than the default one |
| `native` | the machine that builds | also the choice for arm64 hosts |

The AMX path needs a Linux kernel of 5.16 or newer on the host (the process has to ask the kernel
for permission to use the tile registers). In a container nothing else is required.

## Without a container

```bash
cd engine && cargo build --release
./target/release/typhoon-asr-server --models-dir ../models --workers 8 --api-key "$KEY"
```

`engine/.cargo/config.toml` compiles for the build machine's CPU; build on the kind of machine
that will run the binary, or override `RUSTFLAGS`. The server speaks plain HTTP: put a reverse
proxy with TLS in front of it for anything a browser's microphone has to reach (`getUserMedia` and
`wss://` need HTTPS), and make sure the proxy passes WebSocket upgrades and that its read timeout
is longer than the server's own idle time for streaming sessions (`--stream-idle-timeout`, 60 s),
so that a quiet session is ended by the server, with its final, and not cut by the proxy.

## Sizing

Measured numbers are in [performance.md](performance.md). As a starting point:

- A request occupies one worker thread for as long as it is decoded: for a 3.7 s utterance on a
  Sapphire Rapids core about 16 ms with the 33M model and 34 ms with the 115M, and the time grows
  a little faster than the audio.
- `--workers` = vCPUs. The two hyper-threads of a core share its AMX unit and its L2, so the
  second worker on a core adds little throughput — but it keeps latency low while the machine is
  not saturated.
- Memory: about 0.4 GB per loaded 33M model and 0.9 GB per 115M model, plus the activations of
  the requests in flight.
- Several pods packed on one node share its L3 and its memory bandwidth, and this engine is bound
  by exactly those. Four 4-vCPU pods on a 16-vCPU node each delivered about 70 % of what a pod with
  the node to itself did. Size from a load test on the node type you will use, with the pods packed
  the way they will run.
- Long recordings cost more than their length suggests (the encoder attends over the whole
  utterance): five minutes of audio take the 33M model about 12 s of one core and ten minutes
  about 53 s; the 115M model takes about 30 s and two minutes. The server refuses a request over `--max-audio` seconds (300 by default; the
  chart's `server.maxAudio`) with 413. Split long recordings into segments of tens of seconds on
  the client, or use the WebSocket endpoint, which segments at pauses. If you raise the limit,
  raise the memory limit and the timeouts in front of the server with it: two 30-minute files at
  once had a 4 GiB pod killed.

## Kubernetes

[`engine/deploy/helm/typhoon-asr`](../engine/deploy/helm/typhoon-asr) is a Helm chart: the
Deployment and its Service and, each behind a value, the Secret for the API key, an Ingress, a
HorizontalPodAutoscaler on the server's queue depth, a PodDisruptionBudget and the objects
Prometheus finds the pods by. Its [README](../engine/deploy/helm/typhoon-asr/README.md) has the
values; its defaults are the settings this section arrives at.

```bash
helm install asr engine/deploy/helm/typhoon-asr --namespace speech --create-namespace \
  --set image.repository=REGISTRY/typhoon-asr-server --set image.tag=0.1.1 \
  --set apiKey.value="$KEY" --set autoscaling.enabled=true
```

The same objects as plain manifests to read or edit by hand:
[`engine/deploy/k8s/deployment.yaml`](../engine/deploy/k8s/deployment.yaml) (a Secret, a Deployment
and a Service) and [`autoscaling.yaml`](../engine/deploy/k8s/autoscaling.yaml) (the autoscaler and
the PodDisruptionBudget). What follows is what load tests on GKE showed (4-vCPU pods on 16-vCPU
Emerald Rapids nodes, the 115M model, 200 closed-loop clients sending 20-second clips).

### Scale on queue depth, not on CPU

`GET /metrics` exports `asr_inflight`: the requests queued or being decoded in the pod. It is the
right signal because it says how much work is waiting, where CPU utilisation only says the pod is
busy.

- An HPA on CPU (target 60 %) multiplies the replica count by at most busy/target per step. From
  one pod under a sudden load it took about five minutes to reach the size that held p95 under two
  seconds.
- An HPA on `asr_inflight` computes the size it needs in one step: `replicas = ceil(sum of
  inflight / target)`. It got there in one or two steps, about 90 seconds — and that time was node
  start-up, not the autoscaler.
- **The target is the level you will run at.** With the target equal to the pod's `--workers`
  (one request per worker thread) p95 settled between one and one and a half seconds; with twice
  that, requests queue behind each other and p95 stayed at three to five seconds no matter how
  quickly the pods arrived.
- A spare node (low-priority placeholder pods that real pods evict) only speeds up the first
  wave. If cold starts matter, keep `minReplicas` where the usual load is.

### Scale down without dropping requests

When a pod is removed, Kubernetes sends it SIGTERM and removes it from the Service's endpoints *at
the same time* — and the nodes' proxies learn about the removal a few seconds later. A server that
closes its listener on SIGTERM therefore refuses the requests still being routed to it.

`--drain-delay S` handles this: on SIGTERM `/healthz` turns 503 at once (readiness fails), the
server keeps accepting and answering requests for S seconds, then closes the listener, finishes
what is in flight and exits. In the tests, scaling from 30 pods to 2 under light load lost 66–96
requests per round with no delay, still lost some with 8 seconds, and lost none with 20 seconds
(GKE's kube-proxy syncs its rules at most every 10 seconds). While it drains, the server answers
every request with `Connection: close`: a keep-alive client opens a new connection for its next
request, which the Service sends to a pod that stays, so that no connection is left to meet the
listener as it closes. So:

- `--drain-delay 20`, and `terminationGracePeriodSeconds` = that plus your longest request;
- liveness on `/livez`, readiness on `/healthz` (a draining pod must fail readiness without being
  restarted);
- a PodDisruptionBudget, so node drains take one pod at a time;
- a slow scale-down policy (a few minutes of stabilisation, a few pods per minute): pods are cheap
  to keep for a moment and slow to get back.

A streaming session is not a request in flight: it lives in its pod for as long as the client
talks, and it cannot move. So a pod that is asked to stop ends its sessions itself: each gets the
final of its open segment and `done` with `"reason": "shutdown"`, and the client connects again.
The pod does this when the drain delay is over, not at the signal — for the same reason the
listener stays open: for some seconds after the signal the Service still routes to pods that are
leaving, and a client that reconnects at once is sent to one of them. In a rollout of three pods
under 30 live streams, sessions ended at the signal were refused 231 times before the 53 of them
found a pod that stays; ended when the delay is over, each client reconnected once and none was
refused.

### What the chart was put through

The Helm chart with its defaults on GKE (three 4-vCPU pods on 16-vCPU Emerald Rapids nodes, three
models in the image, an internal load balancer), with 24 keep-alive HTTP clients sending 4-second
clips back to back and 30 clients streaming speech in real time for the whole of each event; a
streaming client whose session the server ends connects again, as a real one would:

| event | HTTP requests | failed | sessions the pods ended | sessions cut | reconnects refused |
|---|---:|---:|---:|---:|---:|
| rolling update of every pod, cache-aware sessions | 33,913 | 0 | 30 | 0 | 0 |
| rolling update of every pod, per-segment sessions | 31,442 | 0 | 30 | 0 | 0 |
| scale from three pods to one and back | 21,442 | 0 | 25 | 0 | 0 |
| drain of the node that held all three pods | 48,132 | 0 | 34 | 0 | 0 |

Every session a pod ended got its `final` and `done`, and a pod's log showed no request in flight
when its listener closed. The PodDisruptionBudget made the drain take the pods one at a time
(`Cannot evict pod as it would violate the pod's disruption budget`, then a retry). Forcing a pod
away (`kubectl delete pod --grace-period=0 --force`) cost the requests that were on it, 11 of
22,905, and nothing after that; the replacement was ready in under 45 seconds. A new API key
through `helm upgrade` replaced the pods, after which the old key got 401 and the new one 200.

The autoscaler was run through GKE's managed Prometheus and the Stackdriver custom-metrics
adapter (`autoscaling.metricName: "prometheus.googleapis.com|asr_inflight|gauge"`, two to six
pods, the target at the chart's default of one request per worker). Switched on for the running
release, it had its metric 40 seconds later and left the three pods as they were. A step from 4
to 48 clients took it from three pods to six in about 30 seconds — the nodes had room; a node
that has to be started first adds its start-up time — and three minutes after the load was back
at 4 clients it went to two. None of the 116,577 requests of the three phases failed.

What did not hold at first, and is fixed in the server or the chart as a result: weights exported
with mode 0600 that the non-root pods could not read; sessions cut without a word when a pod
exited; `done` lost to a TCP reset when the server closed a socket its client was still writing
to; sessions ended at the signal, before the Service had stopped routing to the pod; one request
in 35,000 lost to a keep-alive connection that met the closing listener; and no limit on the
audio of one request, which let two 30-minute files have a pod killed for its memory.

### Load balancing

Requests take tens to hundreds of milliseconds each and a pod serves only `--workers` at once, so
how requests are spread matters more than for a typical web service. With clients that keep their
connections open, a connection-level balancer gives each pod a steady share. With a new connection
per request and random routing, some pods are handed more than their workers can take while others
idle, and the slowest pod sets the tail latency: in the tests 21 pods held 200 keep-alive clients
at a p95 of 1.3 s, while clients that opened a connection per request needed about a third more
pods for the same p95. Prefer keep-alive clients, or a balancer that routes by least outstanding
requests.

## Security notes

- Set `--api-key` (or `TYPHOON_API_KEY`) on anything reachable from outside; without it the API is
  open. Give browsers session tokens from `POST /v1/session`, not the key itself.
- `/healthz`, `/livez`, `/metrics`, `/v1/models` and the test page are served without a key. Keep
  them off the public side of your proxy if that matters to you.
- CORS is open to every origin, which is what a browser client on another host needs; restrict it
  at the proxy if yours does not.
- Audio is decoded with ffmpeg when it is not plain 16 kHz PCM wav. Keep the image's ffmpeg up to
  date, and reject formats you do not need at the proxy if you accept uploads from strangers.
- The server stores no audio and no transcripts. It does not log HTTP requests; for a stream it
  logs one line per segment with its timing and the length of the text, never the text.
