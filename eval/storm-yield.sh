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
#      SY_PRIME(1) - read the warm corpora into the tier first, so the measured cohort is warm.
#      SY_CLEAN_N(0) - after the storm drains, run a second cohort of the SAME size on the SAME
#      corpora with no cold read in flight. Boot 130434 got its clean half from a later round on
#      the same box; without that second wave a shade arm reports only the shaded median and the
#      ratio, which is the number the pass condition is written in, has no denominator.
#      SY_WARM_SEED / SY_COLD_SEED - set them to hold a corpus across arms; by default the cold
#      seed is unique per arm, because the first arm's cold prompt would otherwise be warm for the
#      second and there would be no storm left to price.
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
CLEAN_N=${SY_CLEAN_N:-0}
# A seed no other harness used: the cold stream must not be in the tier, or there is no storm.
COLD_SEED=${SY_COLD_SEED:-20261299}
WARM_SEED=${SY_WARM_SEED:-20261202}
PRIME=${SY_PRIME:-1}
# A cold prompt has to be cold for this arm only: hash the name so no two arms share one.
if [ -z "${SY_COLD_SEED:-}" ]; then
  COLD_SEED=$(( 20261299 + $(printf %s "$SY_ARM" | cksum | cut -d" " -f1) % 5000 ))
else
  COLD_SEED=$SY_COLD_SEED
fi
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

# The tier is what makes the warm cohort warm, and it survives the restart, so one arm can prime it
# for the rest. Priming reads the same corpora the measurement will reuse: without it every arm
# would measure a cold cohort against a cold insert, which is the ladder, not this question.
if [ "$PRIME" = 1 ]; then
  say "prime: read $WN x $WIN into the tier (gen 32)"
  LB_URL="$URL" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test CS_SEED=$WARM_SEED CS_IGNORE_EOS=1 \
    python3 "$SRC/eval/coldstorm.py" "$WIN" "$WN" "$SY_ARM-prime" 32 > "$OUT/$SY_ARM.prime.jsonl" 2>&1
  say "primed $(tail -1 "$OUT/$SY_ARM.prime.jsonl" | cut -c1-120)"
fi

say "warm n=$WN"
LB_URL="$URL" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test CS_SEED=$WARM_SEED CS_IGNORE_EOS=1 \
  python3 "$SRC/eval/coldstorm.py" "$WIN" "$WN" "$SY_ARM-warm" "$WGEN" >> "$RES" 2>&1 &
WARM=$!

# Insert once the cohort is really decoding: a fixed sleep either fires into the cohort's own
# prefill (which is a storm of two, not an insertion) or loses the window after it has finished.
say "waiting for $WN rows in a window (floor ${DELAY}s, cap 900s)"
start=$(date +%s)
while :; do
  now=$(date +%s)
  el=$(( now - start ))
  rows=$(tail -n 200 "$LOG" | grep -oE "decode_rows=[0-9]+" | cut -d= -f2 | sort -rn | head -1)
  [ "$el" -ge "$DELAY" ] && [ "${rows:-0}" -ge "$WN" ] && { say "ready after ${el}s (rows=$rows)"; break; }
  [ "$el" -ge 900 ] && { say "READY-TIMEOUT after ${el}s (rows=${rows:-0})"; break; }
  sleep 5
done
say "cold insert (seed $COLD_SEED, win $WIN, gen $CGEN)"
INS_AT=$(date +%s)
LB_URL="$URL" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test CS_SEED=$COLD_SEED CS_IGNORE_EOS=1 \
  python3 "$SRC/eval/coldstorm.py" "$WIN" 1 "$SY_ARM-cold" "$CGEN" > "$OUT/$SY_ARM.cold.jsonl" 2>&1 &
COLD=$!

wait $WARM
wait $COLD
if [ "$CLEAN_N" -gt 0 ]; then
  # same concurrency, same corpora, zero cold reads - the clean control has to differ from the
  # shaded cohort in exactly one variable, so it runs after the storm has drained, not beside it
  say "clean control n=$CLEAN_N (no cold read in flight)"
  LB_URL="$URL" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test CS_SEED=$WARM_SEED CS_IGNORE_EOS=1 \
    python3 "$SRC/eval/coldstorm.py" "$WIN" "$CLEAN_N" "$SY_ARM-clean" "$WGEN" \
    >> "$OUT/$SY_ARM.clean.jsonl" 2>&1
  say "clean done $(tail -1 "$OUT/$SY_ARM.clean.jsonl" | cut -c1-110)"
fi
say "load done, reading the ledger"
cp "$LOG" "$OUT/$SY_ARM.log"
python3 "$SRC/eval/yieldreport.py" "$OUT/$SY_ARM.log" "$RES" "$OUT/$SY_ARM.cold.jsonl" \
  $(( INS_AT - ${start:-INS_AT} )) | tee "$OUT/$SY_ARM.yield"
echo ok > "$OUT/$SY_ARM.done"
