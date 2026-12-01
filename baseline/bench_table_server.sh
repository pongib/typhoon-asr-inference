#!/bin/bash
# The server part of the benchmark tables: for every model, the HTTP server under closed-loop load
# from the same machine (engine/tools/loadtest.py over gs2_bench: N clients, each sending its next
# request as soon as the previous one is answered). Run it when nothing else is on the cores.
#
#   baseline/bench_table_server.sh <out dir> "<workers>:<batch>:<clients>[,<clients>...] ..."
#
#   "8:1:8,16,64 4:8:64" = 8 workers without batching at 8, 16 and 64 clients, then 4 workers with
#                          --batch 8 at 64 clients
#
# Environment: SRV (the `typhoon-asr-edge-server` binary), MODELS, DATA and NAMES as in
# bench_table.sh; PY = a Python with aiohttp (default python3); PORT (default 8090); REQUESTS of
# one run (default 3000). Every timestamp is Thai time (ICT, UTC+7).
set -u
OUT=${1:?out dir}; CONFIGS=${2:?configurations}
SRV=${SRV:-engine/target/release/typhoon-asr-edge-server}
MODELS=${MODELS:-models}
DATA=${DATA:-data}
NAMES=${NAMES:-"typhoon-asr-realtime typhoon-asr-edge"}
PY=${PY:-python3}
PORT=${PORT:-8090}
REQUESTS=${REQUESTS:-3000}
LOADTEST=$(cd "$(dirname "$0")/.." && pwd)/engine/tools/loadtest.py
GS2=$DATA/gs2_bench/manifest.jsonl
now() { TZ=Asia/Bangkok date '+%F %T ICT'; }
url=http://127.0.0.1:$PORT
if curl -s -o /dev/null --max-time 1 $url/healthz; then echo "something already answers on port $PORT"; exit 1; fi
for m in $NAMES; do
  [ -f "$MODELS/$m/model.safetensors" ] || { echo "-- $m: not exported here, skipped"; continue; }
  mkdir -p "$OUT/$m"
  for cfg in $CONFIGS; do
    IFS=: read -r W B CLIENTS <<< "$cfg"
    batch=(); [ "$B" -gt 1 ] && batch=(--batch "$B")
    "$SRV" --model "$m=$MODELS/$m" --workers "$W" ${batch[@]+"${batch[@]}"} --port "$PORT" > "$OUT/$m/server_w${W}_b${B}.log" 2>&1 &
    pid=$!
    for _ in $(seq 1 240); do curl -s -o /dev/null --max-time 1 $url/healthz && break; kill -0 $pid 2>/dev/null || break; sleep 0.5; done
    if ! kill -0 $pid 2>/dev/null; then echo "$(now)  $m w$W b$B: the server did not start (see $OUT/$m/server_w${W}_b${B}.log)"; continue; fi
    $PY "$LOADTEST" --url $url/v1/transcribe --manifest "$GS2" --concurrency 8 --requests 400 > /dev/null 2>&1   # warm-up
    for c in ${CLIENTS//,/ }; do
      f="$OUT/$m/server_w${W}_b${B}_c$c.json"
      $PY "$LOADTEST" --url $url/v1/transcribe --manifest "$GS2" --concurrency "$c" --requests "$REQUESTS" --out "$f" > "$f.summary" 2> "$f.err"
      echo "$(now)  $m  $W workers, batch $B, $c clients  rc=$?  $(grep -m1 req_per_min "$f.summary" | sed 's/.*: *//; s/,.*//' | awk '{printf "%.0f req/min", $1}')  mean $(grep -m1 '"mean"' "$f.summary" | sed 's/.*: *//; s/,.*//' | awk '{printf "%.0f ms", $1 * 1000}')"
    done
    # resident memory of the loaded server after the load, in kB
    if [ -r /proc/$pid/status ]; then grep VmHWM /proc/$pid/status | awk '{print $2}' > "$OUT/$m/server_w${W}_b${B}.rss_kb"
    else ps -o rss= -p $pid | tr -d ' ' > "$OUT/$m/server_w${W}_b${B}.rss_kb"; fi
    kill $pid 2>/dev/null; wait $pid 2>/dev/null
  done
done
echo "BENCH_TABLE_SERVER_DONE $(now)"
