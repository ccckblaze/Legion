#!/bin/bash
# Does a cold deep prompt have to stop the streams that are already decoding? (AC922 #459.28, ticket 12.)
#
# #459.27 found the mechanism in code: `pipe.rs:148` drains the decoding groups whenever any prompt
# is being read, so during a storm every ready stream rides a whole-batch step whose size is
# `--max-batch-tokens` (8192 here, ~6.4 s) and samples once per step: 0.15 tok/s. The ladder's wall
# aggregate hides this behind prefill, so this harness measures it directly:
#
#   1. fire SY_WARM_N streams at a window the tier already holds, so they reach decode quickly;
#   2. after SY_DELAY, fire ONE cold stream (a seed no arm ever used) at the same depth;
#   3. when they are done, read what the ready streams actually got, and what the cold one cost.
#
# The number that decides it is `warm_tg_p50` with the arm's flags against the same arm without
# them: a shape that lets ready streams keep sampling while a prompt reads wins. `cold_pf` is the
# price paid for it - if `max-batch-tokens` has to drop to 2048 to win, the cold prompt should not
# take much longer than 4x the steps it needed at 8192.
#
# env: SY_ARM SY_CARDS(4) SY_GPUS(0,1,3,4) SY_PORT(8099) SY_BIN SY_EXTRA SY_TIER SY_TIMING(3)
#      SY_WARM_N(4) SY_WIN(131000) SY_WARM_GEN(1200) SY_COLD_GEN(96) SY_DELAY(70)
set -u
SRC=/data/work/legion-src-tier
LANE=/data/work/legion/legion-lane.sh
LOGD=/data/work/legion/logs
OUT=/data/work/legion

SY_ARM=${SY_ARM:?set SY_ARM}
CARDS=${SY_CARDS:-4}
GPUS=${SY_GPUS:-0,1,3,4}
PORT=${SY_PORT:-8099}
BIN=${SY_BIN:-}
EXTRA=${SY_EXTRA:-}
TIER=${SY_TIER:-/data/cache/conv-tier-fw}
TIMING=${SY_TIMING:-3}
WN=${SY_WARM_N:-4}
WIN=${SY_WIN:-131000}
WGEN=${SY_WARM_GEN:-1200}
CGEN=${SY_COLD_GEN:-96}
DELAY=${SY_DELAY:-70}
# A seed no other harness used: the cold stream must not be in the tier, or there is no storm.
COLD_SEED=${SY_COLD_SEED:-20261299}
WARM_SEED=${SY_WARM_SEED:-20261202}
TAKEN=0

restore() {
  [ "$TAKEN" = 1 ] || return 0
  echo "[$(date -Iseconds)] restoring production on $CARDS cards"
  bash "$LANE" "$CARDS" restart >/dev/null 2>&1 || echo "RESTORE-FAIL: run legion-lane.sh $CARDS restart by hand"
}
trap restore EXIT

if pgrep -f "[s]erve --model" >/dev/null 2>&1 || [ -e /data/work/legion/.ladder.lock ]; then
  echo "LANE-BUSY: an engine or a ladder is live, refusing to start" >&2
  exit 3
fi
echo $$ > /data/work/legion/.ladder.lock
trap 'rm -f /data/work/legion/.ladder.lock; restore' EXIT

KEY=$(grep -m1 '^export LEGION_API_KEY' /data/work/legion/lane.env | cut -d'"' -f2)
LANEF=$OUT/lane-$SY_ARM.env
{
  echo "source /data/work/legion/lane.env"
  echo "export LEGION_PORT=$PORT"
  echo "export LEGION_GPUS=$GPUS"
  echo "export LEGION_GUARD=0"
  echo "export LEGION_DEBUG_STEP_TIMING=$TIMING"
  echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --conv-disk-gib 128 $EXTRA\""
  [ -n "$BIN" ] && echo "export LEGION_BIN=$BIN"
} > "$LANEF"

say() { echo "[$(date -Iseconds)] $*"; }
say "arm=$SY_ARM extra='$EXTRA' warm=$WN x $WIN tier=$TIER"
TAKEN=1
env "LEGION_LANE_ENV=$LANEF" bash "$LANE" "$CARDS" restart > "$OUT/$SY_ARM.boot" 2>&1
ok=0
for i in $(seq 1 90); do
  curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && { ok=1; break; }
  sleep 5
done
[ "$ok" = 1 ] || { say "BOOT-FAIL"; exit 1; }
LOG=$(ls -t "$LOGD"/legion-"$CARDS"-*.log | head -1)
say "booted log=$(basename "$LOG")"

URL="http://127.0.0.1:$PORT"
RES=$OUT/$SY_ARM.warm.jsonl
: > "$RES"
say "warm n=$WN"
LB_URL="$URL" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test CS_SEED=$WARM_SEED CS_IGNORE_EOS=1 \
  python3 "$SRC/eval/coldstorm.py" "$WIN" "$WN" "$SY_ARM-warm" "$WGEN" >> "$RES" 2>&1 &
WARM=$!

sleep "$DELAY"
say "cold insert (seed $COLD_SEED, win $WIN, gen $CGEN)"
LB_URL="$URL" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test CS_SEED=$COLD_SEED CS_IGNORE_EOS=1 \
  python3 "$SRC/eval/coldstorm.py" "$WIN" 1 "$SY_ARM-cold" "$CGEN" > "$OUT/$SY_ARM.cold.jsonl" 2>&1 &
COLD=$!

wait $WARM
wait $COLD
say "load done, reading the ledger"
cp "$LOG" "$OUT/$SY_ARM.log"
python3 "$SRC/eval/yieldreport.py" "$OUT/$SY_ARM.log" "$RES" "$OUT/$SY_ARM.cold.jsonl" "$DELAY" \
  | tee "$OUT/$SY_ARM.yield"
echo ok > "$OUT/$SY_ARM.done"
