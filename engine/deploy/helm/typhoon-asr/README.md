# typhoon-asr: a Helm chart for the server

A Deployment of `typhoon-asr-server` with its Service, and — each behind a value — a Secret
for the API key, an Ingress, a HorizontalPodAutoscaler on the server's queue depth, a
PodDisruptionBudget and the objects two kinds of Prometheus discover targets by. The defaults are
what the load tests in [docs/deployment.md](../../../../docs/deployment.md) arrived at.

## Install

Build the image and push it where the cluster can pull it:

```bash
# from the repository root; every exported model under models/ is baked in
docker build -f engine/deploy/Dockerfile -t REGISTRY/typhoon-asr-server:0.1.1 .
docker push REGISTRY/typhoon-asr-server:0.1.1
```

Then:

```bash
helm install asr engine/deploy/helm/typhoon-asr \
  --namespace speech --create-namespace \
  --set image.repository=REGISTRY/typhoon-asr-server \
  --set image.tag=0.1.1 \
  --set apiKey.value="$(openssl rand -hex 24)"

kubectl -n speech rollout status deployment/asr-typhoon-asr
helm -n speech test asr          # the Service answers, lists its models, transcribes a second of silence
```

`image.repository` is the only value without a default. Without `apiKey.value` (or
`apiKey.existingSecret`) the API is open to whoever reaches the Service, and the install notes say
so.

## Where the models come from

The server serves every directory under `/models` that holds an exported model.

| `models.source` | `/models` is | when |
|---|---|---|
| `image` (default) | part of the image | the simplest: one image is one set of models, a new model is a new tag |
| `pvc` | `models.existingClaim`, mounted read-only | models change without a rebuild; the claim has to be mountable by every pod (ReadOnlyMany or ReadWriteMany for more than one node) |
| `hostPath` | `models.hostPath.path` of the node, read-only | single-node clusters and tests |

For `pvc` and `hostPath` build the image without models
(`--build-arg MODELS=engine/deploy/no_models`) and copy the exported directories
(`models/<name>/` with `config.json`, `vocab.json`, `tokenizer.json`, `model.safetensors`, and the
keyword verifier files of a hybrid checkpoint) onto the volume. The pods run as user 10001: the
files have to be readable by it (`chmod -R a+rX` on the directory; weights exported before this
chart existed are readable by their owner only). The image build does this itself for the models
it bakes in.

## Sizing

`server.workers` is the number of requests a pod decodes at once; keep it equal to the CPUs the pod
requests (`resources.requests.cpu`), and `limits.cpu` equal to the request so that the pod is not
throttled in the middle of a request. A loaded 33M model takes about 0.4 GB of memory and a 115M
model about 0.9 GB; add room for the requests in flight.

A request costs more than the length of its audio suggests, because the encoder attends over the
whole utterance: on a 4-vCPU pod of an Emerald Rapids node the 33M model took 0.5 s for one
minute of audio, 12 s for five and 53 s for ten, the 115M model 1.3 s, 28 s and 120 s, and a
30-minute file was still running after
ten minutes with more than 2 GB of memory to itself — the second such request had the pod killed
for its memory. `server.maxAudio` (300 s) is the most one request may carry; keep
`server.longestRequest`, the memory limit and the timeouts of whatever is in front in step with
it if you raise it.

The AMX path needs Sapphire Rapids or later. Label the nodes that have it and set `nodeSelector`;
on other CPUs the server runs its f32 path, which gives the same text several times slower. The
default image is compiled for Sapphire Rapids and does not start on a CPU without AVX-512: for other
nodes build with `--build-arg TARGET_CPU=x86-64-v3` (or `native` on arm64).

## Autoscaling

```yaml
autoscaling:
  enabled: true
  minReplicas: 2
  maxReplicas: 48
```

The HorizontalPodAutoscaler reads `asr_inflight` (requests queued or being decoded, per pod) as a
Pods metric and holds it at `server.workers` — one request per worker thread — unless
`autoscaling.target` says otherwise. The cluster has to serve that metric through the custom
metrics API:

- **prometheus-adapter** with a Prometheus that scrapes the pods. `metrics.podAnnotations` (on by
  default) adds the `prometheus.io/*` annotations; with the Prometheus Operator set
  `metrics.serviceMonitor.enabled` instead.
- **GKE managed Prometheus**: `metrics.gkePodMonitoring.enabled`, the Stackdriver custom-metrics
  adapter, and `autoscaling.metricName: "prometheus.googleapis.com|asr_inflight|gauge"`.

Streaming sessions of a cache-aware checkpoint do not go through the worker queue, so
`asr_inflight` does not see them. `asr_stream_sessions` counts the open sessions of a pod;
`autoscaling.streamSessionsTarget` adds it to the autoscaler as a second metric.

Scale-down is slow on purpose (three minutes of stabilisation, four pods a minute), and a
PodDisruptionBudget lets node drains take one pod at a time.

## Rollouts and scale-down

A pod that is asked to stop answers 503 on `/healthz` at once and keeps serving for
`server.drainDelay` seconds, so the Service has dropped it before its listener closes; then it
finishes the requests in flight. The readiness probe is `/healthz`, the liveness probe `/livez` (a
draining pod must fail readiness without being restarted), and a rollout starts the new pods before
it stops old ones.

A streaming session lives in one pod and is not carried over. A pod that is asked to stop keeps
its sessions through `server.drainDelay` and then ends them itself: each gets the final of its
open segment and `done` with `"reason": "shutdown"`, and the connection is closed properly, so the
client knows what it has and connects again — to another pod, since the Service has dropped this
one by then. `server.drainStreams` is how long a session whose last decode is still running is
waited for after the listener has closed. `terminationGracePeriodSeconds` is `server.drainDelay`
plus the larger of `server.longestRequest` and `server.drainStreams`.

## Streaming through an Ingress

`/v1/stream` is a WebSocket. The proxy in front has to pass the upgrade, and its read timeout has
to be longer than `server.streaming.idleTimeout` (60 s by default), or it cuts quiet sessions
before the server ends them properly. For ingress-nginx:

```yaml
ingress:
  enabled: true
  className: nginx
  annotations:
    nginx.ingress.kubernetes.io/proxy-read-timeout: "120"
    nginx.ingress.kubernetes.io/proxy-send-timeout: "120"
  hosts:
    - host: asr.example.com
      paths: [{path: /, pathType: Prefix}]
  tls:
    - secretName: asr-example-com
      hosts: [asr.example.com]
```

A browser's microphone needs HTTPS (`wss://`), so terminate TLS at the Ingress. `/healthz`,
`/livez`, `/metrics`, `/v1/models` and the test page are served without a key: keep them off the
public side if that matters to you.

## Values

| value | default | |
|---|---|---|
| `image.repository` | — | required |
| `image.tag` | the chart's `appVersion` | |
| `replicaCount` | `2` | ignored when `autoscaling.enabled` |
| `server.workers` | `4` | requests decoded at once per pod |
| `server.drainDelay` | `20` | seconds of serving after SIGTERM |
| `server.maxAudio` | `300` | seconds of audio one request may carry (`0` = no limit); a longer one gets 413 |
| `server.longestRequest` | `40` | seconds; with `drainDelay` and `drainStreams` it gives the grace period |
| `server.drainStreams` | `10` | seconds a stopping pod gives a streaming session that is still finishing |
| `server.defaultModel` | first directory | the model of a request that names none |
| `server.batch` | `1` | `> 1`: a worker takes up to this many waiting requests through the engine together |
| `server.streaming.idleTimeout` | `60` | seconds without a message before a streaming session is ended; `0` = never |
| `server.streaming.backlog` | `30` | seconds of undecoded audio a session may hold before its socket is left unread |
| `server.extraArgs`, `server.extraEnv` | `[]` | further flags and environment variables of the server |
| `apiKey.value` / `apiKey.existingSecret` / `apiKey.secretKey` | — / — / `api-key` | the master key: a Secret made by the chart, or yours |
| `models.source` | `image` | `image`, `pvc` (`models.existingClaim`) or `hostPath` (`models.hostPath.path`) |
| `service.type`, `service.port` | `ClusterIP`, `80` | |
| `ingress.*` | off | |
| `resources` | 4 CPUs, 2–4 GiB | |
| `autoscaling.*` | off | see above |
| `podDisruptionBudget.enabled`, `.maxUnavailable` | `true`, `1` | |
| `metrics.podAnnotations` | `true` | `prometheus.io/*` on the pods |
| `metrics.serviceMonitor.enabled`, `metrics.gkePodMonitoring.enabled` | `false` | need their CRDs |
| `podSecurityContext`, `securityContext` | user 10001, read-only root, no capabilities | |
| `probes.*` | | periods and thresholds of the three probes |
| `nodeSelector`, `tolerations`, `affinity`, `topologySpreadConstraints`, `priorityClassName` | — | |

`ci/` holds three sets of values the chart is linted and rendered with.
