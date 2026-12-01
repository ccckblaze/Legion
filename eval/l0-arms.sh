#!/bin/bash
# AC922 layer 0: which cheap flag keeps decode alive inside a full-window cold storm.
#
# The production ledger (docs/ac922-prefill-shaping.md, runbook #445/#457) says ~93% of wall time
# in a cold storm is prefill, and during it the already-decoding rows fall from ~30 tok/s to 0.3-4.
# This harness boots the 4-card shape once per arm with ONE flag different, on port 8099 with an
# empty conv tier, and fires the same N seeded full-window corpora at it (`coldstorm.py` fixes the
# seed so every arm prefills identical, never-before-seen text).
#
# Arms, and why each one is here:
#   ctl     the adopted production shape, including C1 (`--conv-state-cache-mib 2048`).
#   async   `--long-dataflow-async`: stages hand residuals over without the host waiting and queue
#           the next micro-chunk while the graph runs. Its own help says "same kernels and bytes,
#           same outputs" and "use it for long prompts over 3-4 GPUs" - so it needs no quality
#           gate, only a rate measurement, and it aims at exactly the observed shape.
#   gather  `--admit-gather-ms 5`: an idle server waits 5 ms so a burst starts its prompts in the
#           same step. NOTE: the pricing quoted for this ticket (16 users 231.5 -> 233.0) belongs
#           to THIS flag, not to `--deterministic-gather-ms`, which is inert without `--deterministic`
#           (production sets neither) and defaults to 200 ms, not off.
#   slots   `--prefill-slots 2`: fewer prompts read at once, so each leaves prefill sooner and each
#           one's recurrent-state slot set is smaller. Weakness on the record: the help argues the
#           other direction for short prompts ("at 16 they start together"), so this arm is a test
#           of a hypothesis about *deep* rows, not a restatement of upstream's claim.
#
# Everything is env/flag level: rollback is a restart with the production lane.env, which the
# script does by itself at the end, so an interrupted session still returns the lane.
set -u
SRC=/data/work/legion-src-tier
LANE=/data/work/legion/legion-lane.sh
TIER=/data/cache/conv-tier-l0
LOGD=/data/work/legion/logs
OUT=/data/work/legion
PORT=${PORT:-8099}
CARDS=${CARDS:-4}
GPUS=${GPUS:-0,1,3,4}
WIN=${WIN:-261000}
N=${N:-4}
# 256 generated tokens per stream: the aggregate is what is being compared, and a starved rider
# at 0.6 tok/s would make a 1024-token arm an hour long on its own. The depth - which is the
# variable that decides whether the flags can do anything - comes from the prompt side.
GEN=${GEN:-256}
ARMS=${ARMS:-"ctl async gather slots"}
KEY=$(grep -m1 '^export LEGION_API_KEY' /data/work/legion/lane.env | cut -d'"' -f2)
[ -r "$SRC/eval/coldstorm.py" ] || { echo "missing $SRC/eval/coldstorm.py"; exit 9; }
cd "$SRC" || exit 9

armflag() {
  case "$1" in
    ctl) echo "" ;;
    async) echo "--long-dataflow-async" ;;
    gather) echo "--admit-gather-ms 5" ;;
    slots) echo "--prefill-slots 2" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

wait_health() {
  local i
  for i in $(seq 1 360); do
    if curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; then return 0; fi
    sleep 5
  done
  return 1
}

for arm in $ARMS; do
  F=$(armflag "$arm") || break
  rm -f "$OUT/l0-$arm.done"
  # One lane file per arm, generated from the production lane.env so the shape cannot drift:
  # the only difference between two arms is $F and the empty tier directory.
  . /data/work/legion/lane.env
  {
    echo "source /data/work/legion/lane.env"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_GPUS=$GPUS"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA $F --conv-disk $TIER --conv-disk-gib 128\""
  } > "$OUT/lane-l0-$arm.env"
  rm -rf "$TIER"; mkdir -p "$TIER"
  LEGION_LANE_ENV="$OUT/lane-l0-$arm.env" bash "$LANE" "$CARDS" restart > "$OUT/l0-$arm.boot" 2>&1
  if ! wait_health; then
    echo "BOOT-FAIL" > "$OUT/l0-$arm.done"
    LEGION_LANE_ENV=/data/work/legion/lane.env bash "$LANE" "$CARDS" stop >/dev/null 2>&1
    break
  fi
  PID=$(cat "$LOGD/lane-$CARDS.pid" 2>/dev/null)
  {
    echo "# arm=$arm date=$(date -Iseconds) flag='$F'"
    echo "# bin=$(cat /data/work/legion/bin-c1.sha 2>/dev/null) head=$(cat /data/work/legion/bin-c1.head 2>/dev/null)"
    tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null; echo
  } > "$OUT/l0-$arm.bootfacts"
  LB_URL="http://127.0.0.1:$PORT" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test \
    python3 eval/coldstorm.py "$WIN" "$N" "$arm" "$GEN" > "$OUT/l0-$arm.out" 2>&1
  cp "$(ls -t "$LOGD"/legion-"$CARDS"-*.log | head -1)" "$OUT/l0-$arm.log"
  python3 eval/logband.py "$OUT/l0-$arm.log" > "$OUT/l0-$arm.band" 2>&1
  python3 eval/deepprobe.py "$OUT/l0-$arm.log" 100000 > "$OUT/l0-$arm.deep" 2>&1
  du -sh "$TIER" | cut -f1 > "$OUT/l0-$arm.tier"
  echo "ok" > "$OUT/l0-$arm.done"
  LEGION_LANE_ENV="$OUT/lane-l0-$arm.env" bash "$LANE" "$CARDS" stop >/dev/null 2>&1
  sleep 5
done

# Return the lane: the production shape on 8090, whatever happened above.
LEGION_LANE_ENV=/data/work/legion/lane.env bash "$LANE" "$CARDS" restart > "$OUT/l0-restore.out" 2>&1
echo "restored=$(date -Iseconds)" > "$OUT/l0-arms.done"
