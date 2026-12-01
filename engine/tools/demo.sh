#!/usr/bin/env bash
# The test page on this machine in one step: builds the server when its sources are newer than the
# binary, prepares the sample clips from thai-contextasr-bench when the benchmark is under data/,
# serves every exported model under models/ and opens the page in the browser.
#
#   engine/tools/demo.sh [--port 8080] [--workers 4]
set -euo pipefail
cd "$(dirname "$0")/../.."
PORT=8080
WORKERS=4
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT=$2; shift 2 ;;
    --workers) WORKERS=$2; shift 2 ;;
    *) echo "usage: $0 [--port N] [--workers N]" >&2; exit 2 ;;
  esac
done

BIN=engine/target/release/typhoon-asr-edge-server
if [ ! -x "$BIN" ] || [ -n "$(find engine/crates \( -name '*.rs' -o -name '*.html' -o -name 'Cargo.toml' \) -newer "$BIN" | head -1)" ]; then
  (cd engine && cargo build --release -p typhoon-asr --bin typhoon-asr-edge-server)
fi

MODELS=()
for d in models/*/; do
  [ -f "$d/model.safetensors" ] && MODELS+=(--model "${d%/}")
done
if [ ${#MODELS[@]} -eq 0 ]; then
  echo "no exported model under models/ (README, quick start step 1)" >&2
  exit 1
fi

SAMPLES=()
if [ -f data/contextasr/manifest.jsonl ]; then
  [ -f data/demo/index.json ] || python3 engine/tools/make_demo_samples.py --bench data/contextasr --out data/demo
  SAMPLES=(--samples data/demo)
fi

URL="http://127.0.0.1:$PORT/"
(
  sleep 4
  if command -v open >/dev/null; then open "$URL"; elif command -v xdg-open >/dev/null; then xdg-open "$URL"; fi
) &
echo "test page: $URL" >&2
exec "$BIN" --workers "$WORKERS" --port "$PORT" "${MODELS[@]}" "${SAMPLES[@]}"
