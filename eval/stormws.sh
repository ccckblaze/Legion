#!/bin/bash
# stormws.sh - does buying decode rounds between prompt steps fix the 4x123K rider collapse, on the
# production geometry?
#
# Base measured (deep123 mg1, 2026-12-06 16:24): 4 x 122738 cold streams, groups=4/min-group=1,
# wall 341.3 s, aggregate 8.2 tok/s, per-stream tg 29.48 / 6.24 / 3.46 / 2.62 (spread 11.25x), with
# the formation bill at formed=0 and veto_prefilling=42/42 samples. So at 123K the window never
# forms and one stream runs free while three ride along - §69.17's pathology, reproduced on the
# current binary and the real four-card shape.
#
# f10.sh priced `LEGION_DECODE_WALL_SHARE` on a different fixture (ws20 ~54 rounds/+25 % PP, ws45
# ~135 rounds/+82 % PP, tg ~6.8/~17) and S69.17 left "ws45 decides" open. This arm re-prices it on
# the storm that actually matters: same seed, same corpora, but a fresh boot and a fresh conv-tier
# per arm, so every arm's prefill is cold and the only difference is the schedule.
#
#   ws45  the counted lever: after each prompt-bearing step the decoding rows get 45 % of its wall.
#   ps1   the structural cheap shot: one prompt slot, so steps stay short and veto_prefilling
#         windows close sooner (the same fixture with `--prefill-slots 1`).
set -uo pipefail
cd /data/work/legion || exit 2
OUT=${OUT:-/data/work/logs/stormws}; mkdir -p "$OUT"
BIN=${BIN:-/data/work/legion/bin-moe.log.new}
PORT=${PORT:-8099}
WIN=${WIN:-122880}
NSTR=${NSTR:-4}
GEN=${GEN:-700}
SEED=${SEED:-20261206}
KEY=$(grep -oE 'sk-lm-[A-Za-z0-9:_-]+' lane.env | head -1)
say() { echo "$(date +%F_%H:%M:%S) $*" | tee -a "$OUT/chain.log"; }

arm() { # arm <label> <ws-pct> <prefill-slots>
  local label=$1 ws=$2 ps=$3
  # lane.sh:16 captures ARM before it sources lane.env at :18, so LEGION_ARM has to come from the
  # environment (writing it in the lane file is silently ignored); LEGION_DECODE_WALL_SHARE is the
  # engine's own var and the sourced lane file is the right channel for it.
  local lane="$OUT/lane.env.$label"
  cp lane.env "$lane"
  printf 'export LEGION_BIN=%s\n' "$BIN" >> "$lane"
  [ "$ws" = "0" ] || printf 'export LEGION_DECODE_WALL_SHARE=%s\n' "$ws" >> "$lane"
  export LEGION_LANE_ENV=$lane LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
  export LEGION_ARM="--prefill-slots $ps --conv-disk /data/cache/conv-tier-sw-$label --conv-disk-gib 96"
  say "$label: ws=$ws prefill-slots=$ps booting"
  ./legion-lane.sh 4 start >"$OUT/start.$label" 2>&1 || { say "$label: start FAILED"; tail -20 "$OUT/start.$label"; return 4; }
  local log; log=$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)
  grep -aq "model loaded" "$log" || { say "$label: REFUSED, no model loaded in $log"; return 6; }
  say "$label: log=$log"
  LB_URL="http://127.0.0.1:$PORT" LB_API_KEY=$KEY LB_MODEL=qwen3.8-flash-next-test \
  CS_SEED=$SEED CS_IGNORE_EOS=1 AB_TIMEOUT=3600 \
    python3.11 eval/coldstorm.py "$WIN" "$NSTR" "$label" "$GEN" | tee "$OUT/$label.json"
  sleep 10
  grep -aE "decode window formation" "$log" > "$OUT/formation.$label"
  grep -aE "decode wall rounds" "$log" | tail -400 > "$OUT/wallrounds.$label"
  python3.11 tools/ac922/prodbill.py "$log" > "$OUT/prodbill.$label.txt" 2>&1
  ./legion-lane.sh 4 stop >/dev/null 2>&1
  say "$label: done"
}

for spec in ${ARMS:-"ws45 45 2" "ps1 0 1"}; do
  # shellcheck disable=SC2086
  arm $spec
done
say "stormws: all arms done"
