#!/bin/bash
# One machine's part of the benchmark tables (README, docs/performance.md): every model, one
# request at a time over the public test sets, and the stream capacity of the streaming
# checkpoint. It needs the binary, the exported models, the test sets and a shell - no Python - so
# it also runs inside the server's container image. The JSON files it writes are turned into the
# tables by bench_table.py. Run it when nothing else is on the cores.
#
#   baseline/bench_table.sh <out dir> "<thread counts>" <threads of the long runs> <streams at once>
#
# Environment:
#   BIN     the `typhoon-asr-edge` binary        (default engine/target/release/typhoon-asr-edge)
#   MODELS  directory of exported models         (default models)
#   DATA    directory with <set>/manifest.jsonl  (default data; a set without a manifest is skipped)
#   NAMES   the models to run                    (default: the three public ones that are there)
#   STREAMING  the cache-aware checkpoint        (default typhoon-asr-edge-streaming)
# every timestamp is Thai time (ICT, UTC+7)
set -u
OUT=${1:?out dir}; THREADS=${2:?thread counts}; TLONG=${3:?threads of the long runs}; STREAMS=${4:?streams at once}
BIN=${BIN:-engine/target/release/typhoon-asr-edge}
MODELS=${MODELS:-models}
DATA=${DATA:-data}
NAMES=${NAMES:-"typhoon-asr-realtime typhoon-asr-edge typhoon-asr-edge-streaming"}
STREAMING=${STREAMING:-typhoon-asr-edge-streaming}
now() { TZ=Asia/Bangkok date '+%F %T ICT'; }
mkdir -p "$OUT"
{
  echo "started: $(now)"
  echo "kernel: $(uname -srm)"
  if [ -r /proc/cpuinfo ]; then
    echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ //')"
    echo "logical cpus: $(grep -c ^processor /proc/cpuinfo)"
    echo "cores per socket: $(grep -m1 'cpu cores' /proc/cpuinfo | cut -d: -f2 | tr -d ' ')"
    echo "amx: $(grep -c amx_tile /proc/cpuinfo) of $(grep -c ^processor /proc/cpuinfo) logical cpus"
    echo "memory: $(grep MemTotal /proc/meminfo | awk '{printf "%.0f GB", $2 / 1048576}')"
    [ -r /sys/fs/cgroup/cpu.max ] && echo "cgroup cpu.max: $(cat /sys/fs/cgroup/cpu.max)"
  else
    echo "cpu: $(sysctl -n machdep.cpu.brand_string)"
    echo "performance cores: $(sysctl -n hw.perflevel0.physicalcpu), efficiency cores: $(sysctl -n hw.perflevel1.physicalcpu)"
    echo "memory: $(sysctl -n hw.memsize | awk '{printf "%.0f GB", $1 / 1073741824}')"
    echo "os: macOS $(sw_vers -productVersion)"
    echo "power: $(pmset -g batt | head -1)"
  fi
  echo "threads: $THREADS; long runs: $TLONG; streams at once: $STREAMS"
} > "$OUT/machine.txt"
cat "$OUT/machine.txt"

# <label> <out json> <arguments of the binary...>: one bench run; its JSON summary goes to stdout
bench() {
  local label=$1 out=$2; shift 2
  "$BIN" "$@" --out "$out" > "$out.summary" 2> "$out.err"
  local rc=$?
  echo "$(now)  $label  rc=$rc  mean $(grep -m1 '"mean"' "$out.summary" | sed 's/.*: *//; s/,.*//' | awk '{printf "%.2f ms", $1 * 1000}')"
}
manifest() { [ -f "$DATA/$1/manifest.jsonl" ] && echo "$DATA/$1/manifest.jsonl"; }

GS2=$(manifest gs2_bench); TV=$(manifest tvspeech); CTX=$(manifest contextasr)
[ -n "$GS2" ] || { echo "no $DATA/gs2_bench/manifest.jsonl"; exit 1; }
for m in $NAMES; do
  M=$MODELS/$m
  [ -f "$M/model.safetensors" ] || { echo "-- $m: not exported here, skipped"; continue; }
  mkdir -p "$OUT/$m"
  # the first run after a start is slow (page cache, frequency): one that is thrown away
  "$BIN" --threads "$TLONG" bench --model "$M" --manifest "$GS2" --limit 200 > /dev/null 2>&1
  for t in $THREADS; do
    bench "$m gs2_bench t$t" "$OUT/$m/gs2_bench_t$t.json" --threads "$t" bench --model "$M" --manifest "$GS2"
  done
  if grep -q '"ctc": *{' "$M/config.json"; then
    # a hybrid checkpoint decodes with patch decoding by default; greedy is what NeMo's numbers are
    bench "$m gs2_bench greedy t$TLONG" "$OUT/$m/gs2_bench_greedy_t$TLONG.json" --threads "$TLONG" --patch off bench --model "$M" --manifest "$GS2"
  fi
  [ -n "$TV" ] && bench "$m tvspeech t$TLONG" "$OUT/$m/tvspeech_t$TLONG.json" --threads "$TLONG" bench --model "$M" --manifest "$TV"
  [ -n "$CTX" ] && bench "$m contextasr t$TLONG" "$OUT/$m/contextasr_t$TLONG.json" --threads "$TLONG" bench --model "$M" --manifest "$CTX"
done

# real-time streams of the cache-aware checkpoint: N streams at once, one thread each; the audio
# decoded per second of wall time is the number of live streams the machine's compute can carry
M=$MODELS/$STREAMING
if [ -f "$M/model.safetensors" ]; then
  for ctx in 130,12 70,6; do
    f="$OUT/$STREAMING/streams_${ctx/,/_}_x$STREAMS.json"
    "$BIN" --threads 1 --att-context=$ctx stream --model "$M" --manifest "$GS2" --mode cache --concurrency "$STREAMS" > "$f" 2> "$f.err"
    echo "$(now)  $STREAMING streams [$ctx] x$STREAMS  rc=$?  $(grep -m1 audio_per_wall "$f" | sed 's/.*: *//; s/,.*//' | awk '{printf "%.0f streams", $1}')"
    if [ -n "$TV" ]; then
      f="$OUT/$STREAMING/streams_${ctx/,/_}_tvspeech_x$STREAMS.json"
      "$BIN" --threads 1 --att-context=$ctx stream --model "$M" --manifest "$TV" --mode cache --concurrency "$STREAMS" > "$f" 2> "$f.err"
      echo "$(now)  $STREAMING streams [$ctx] x$STREAMS, tvspeech  rc=$?  $(grep -m1 audio_per_wall "$f" | sed 's/.*: *//; s/,.*//' | awk '{printf "%.0f streams", $1}')"
    fi
  done
fi
echo "finished: $(now)" | tee -a "$OUT/machine.txt"
echo "BENCH_TABLE_DONE"
