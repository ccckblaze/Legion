#!/bin/bash
# stormws2.sh - the mechanism ledger for LEGION_DECODE_WALL_SHARE on the dev lane (cards 2/5):
# does wall_rounds actually run during a cold storm, and at what rounds/budget per step?
# The 4-card arms (stormws.sh) proved the schedule effect but logged zero `decode wall rounds`
# lines because the default EnvFilter is info and that line is debug (src/cli/logging.rs:23).
set -uo pipefail
cd /data/work/legion || exit 2
OUT=${OUT:-/data/work/logs/stormws2}; mkdir -p "$OUT"
BIN=${BIN:-/data/work/legion/bin-moe.log.new}
PORT=${PORT:-8097}
WIN=${WIN:-122880}
NSTR=${NSTR:-2}
GEN=${GEN:-700}
SEED=${SEED:-20261206}
KEY=$(grep -oE 'sk-lm-[A-Za-z0-9:_-]+' lane.env | head -1)
say() { echo "$(date +%F_%H:%M:%S) $*" | tee -a "$OUT/chain.log"; }

arm() { # arm <label> <ws-pct>
  local label=$1 ws=$2
  local lane="$OUT/lane.env.$label"
  cp lane.env "$lane"
  printf 'export LEGION_BIN=%s\n' "$BIN" >> "$lane"
  [ "$ws" = "0" ] || printf 'export LEGION_DECODE_WALL_SHARE=%s\n' "$ws" >> "$lane"
  export LEGION_LANE_ENV=$lane LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
  export LEGION_ARM="--conv-disk /data/cache/conv-tier-sw2-$label --conv-disk-gib 48"
  say "$label: ws=$ ws lane2 booting"
  RUST_LOG=legion::engine::lm=debug ./legion-lane.sh 2 start >"$OUT/start.$label" 2>&1 || { say "$label: start FAILED"; tail -20 "$OUT/start.$label"; return 4; }
  local log; log=$(ls -t /data/work/legion/logs/legion-2-*.log | head -1)
  grep -aq "model loaded" "$log" || { say "$label: REFUSED, no model loaded"; return 6; }
  say "$label: log=$log"
  LB_URL="http://127.0.0.1:$PORT" LB_API_KEY=$KEY LB_MODEL=qwen3.8-flash-next-test \
  CS_SEED=$SEED CS_IGNORE_EOS=1 AB_TIMEOUT=3600 \
    python3.11 eval/coldstorm.py "$WIN" "$NSTR" "$label" "$GEN" | tee "$OUT/$label.json"
  sleep 10
  grep -aE "decode wall rounds" "$log" > "$OUT/wallrounds.$label" || true
  grep -aE "decode window formation" "$log" > "$OUT/formation.$label" || true
  ./legion-lane.sh 2 stop >/dev/null 2>&1
  say "$label: done"
}

for spec in ${ARMS:-"wson 45" "wsoff 0"}; do
  # shellcheck disable=SC2086
  arm $spec
done
say "stormws2: all arms done"
