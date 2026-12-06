#!/bin/bash
# deep123.sh - the §69.17 rider claim at real depth: 4 concurrent streams at 123K and at 200K, on the
# production shape (groups=4, min-group=1), read against the whole-step shape (min-group=4).
#
# Why: the mg4card ladder (2026-12-06 16:11-16:20) prices the shape at ~21K depth - min-group 1 beats
# 2 by 13-18% and whole steps by 54-67% - but §69.17's collapse (one stream 30, the others 0.3-4) was
# reported at 123K, and §69.19's dev probe never got past 25K. This uses the repo's own cold-storm
# harness (eval/coldstorm.py: seeded, brand-new corpora per stream, so every arm prefills cold) so the
# arm measures prefill storm + deep decode together, which is the production failure mode.
#
# Lane discipline: kill the lane rather than firewall it, never bind 8090, own conv-tier directory,
# and read the formation bill per arm so a "no gain" number can be told apart from "no window".
# `CS_IGNORE_EOS=1` is what makes these long enough to overlap: the filler is a plausible document,
# so without it every stream stops on its own after 600-700 tokens and the decode phase is 25 s of a
# 60 s arm (coldstorm.py's own note). It changes the stop rule, not what the engine samples, so a
# rate arm may use it and a text/quality arm may not.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=${OUT:-/data/work/logs/deep123}; mkdir -p "$OUT"
BIN=${BIN:-/data/work/legion/bin-moe.log.new}
PORT=${PORT:-8099}
KEY=$(grep -oE 'sk-lm-[A-Za-z0-9:_-]+' lane.env | head -1)
[ -n "$KEY" ] || { echo "no key" >&2; exit 3; }
say() { echo "$(date +%F_%H:%M:%S) $*" | tee -a "$OUT/chain.log"; }

arm() { # arm <min-group> <label>
  local mg=$1 label=$2
  local lane="$OUT/lane.env.$label"
  sed -e "s/^export LEGION_PIPE_MIN_GROUP=.*/export LEGION_PIPE_MIN_GROUP=$mg/" \
      -e "s#^export LEGION_EXTRA=.*#export LEGION_EXTRA=\"--mmproj /data/models/LLM/vision-test/mmproj-BF16.gguf --undeclared-tool-calls call --default-max-tokens 32768 --resident-window-budget 1310720 --spec mtp --spec-draft /data/models/LLM/legion-models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf --spec-depth-stop 65536 --expert-profile /data/work/expert-profile-legion.bin --conv-disk-hydrate-gate-ms 5000 --expert-peer-fetch --served-model-name qwen3.8-flash-next-test --long-micro-per-stage 0 --admit-prefix-wait-ms 60000 --conv-state-cache-mib 2048 --prefill-slots 2\"#" \
      lane.env > "$lane"
  { printf 'export LEGION_BIN=%s\n' "$BIN";
    printf 'export LEGION_ARM="--conv-disk /data/cache/conv-tier-d123-%s --conv-disk-gib 96"\n' "$label"; } >> "$lane"
  export LEGION_LANE_ENV=$lane LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
  say "$label: min-group=$mg booting"
  ./legion-lane.sh 4 start >"$OUT/start.$label" 2>&1 || { say "$label: start FAILED"; tail -20 "$OUT/start.$label"; return 4; }
  local log pid
  log=$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)
  grep -aq "model loaded" "$log" || { say "$label: REFUSED, no model loaded"; return 6; }
  pid=$(cat logs/lane-4.pid 2>/dev/null || pgrep -f "serve --model" | head -1)
  tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null \
    | grep -oE -- "--pipeline-groups [0-9]+ --pipeline-min-group [0-9]+" | head -1 | tee -a "$OUT/chain.log"
  export LB_URL="http://127.0.0.1:$PORT" LB_API_KEY=$KEY LB_MODEL=qwen3.8-flash-next-test
  export CS_IGNORE_EOS=1 AB_TIMEOUT=3600
  # SPECS is "; "-separated "<win> <n> <gen>" triples: the default runs the storm (4x123K), the
  # near-full window (4x200K = 800K tokens of KV against 262144 VRAM + 1179648 host), and the fair
  # C=2 control. Read as an array so each triple survives word splitting.
  local spec_list IFS_BACKUP=$IFS
  spec_list=${SPECS:-"122880 4 700;200000 4 500;122880 2 900"}
  IFS=';' read -r -a SPECS_ARR <<< "$spec_list"; IFS=$IFS_BACKUP
  for spec in "${SPECS_ARR[@]}"; do
    set -- $spec
    say "$label: coldstorm win=$1 n=$2 gen=$3"
    python3.11 eval/coldstorm.py "$1" "$2" "$label-$1x$2" "$3" | tee "$OUT/$label.$1x$2.json"
    sleep 20
  done
  grep -aE "decode window formation" "$log" > "$OUT/formation.$label"
  grep -aE "piped round timing" "$log" > "$OUT/rounds.$label"
  python3.11 tools/ac922/prodbill.py "$log" > "$OUT/prodbill.$label.txt" 2>&1
  ./legion-lane.sh 4 stop >/dev/null 2>&1
  say "$label: done"
}

arm 1 mg1
arm 4 mg4
say "deep123: all arms done"
