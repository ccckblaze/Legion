#!/bin/bash
# Warm full-window concurrency ladder, one boot, interleaved repeats.
#
# Why: two identically-configured boots measured 28.3 and 19.4 tok/s agg on the same
# 4x261K warm storm, so no arm comparison is admissible until the repeat spread is known.
# This boots once and fires the same seeded corpora in an interleaved n sequence (so slow
# drift cannot alias with a shape), with the step ledger on to read model_gb/link_gb_s.
set -u
SRC=/data/work/legion-src-tier
LANE=/data/work/legion/legion-lane.sh
LOGD=/data/work/legion/logs
OUT=/data/work/legion

LD_ARM=${LD_ARM:?set LD_ARM}
LD_CARDS=${LD_CARDS:-4}
LD_GPUS=${LD_GPUS:-0,1,3,4}
LD_PORT=${LD_PORT:-8099}
LD_WIN=${LD_WIN:-261000}
LD_GEN=${LD_GEN:-256}
LD_SEQ=${LD_SEQ:-"4 1 4 2 4 1 4"}
LD_MICRO=${LD_MICRO:-1024}
LD_EXTRA=${LD_EXTRA:-}
# Flags the production shape must not carry for this arm. `lane.env` exports them inside
# `LEGION_EXTRA`, and an arm's delta is appended - which cannot undo a flag. `--spec none` with the
# lane's `--spec-draft <file>` is a boot error, so that pair needs removal, not re-specification.
LD_DROP=${LD_DROP:-}
LD_TIER=${LD_TIER:-/data/cache/conv-tier-fw}
LD_TIMING=${LD_TIMING:-2}
# One extra export line for arms that need an engine env knob rather than an argv flag.
LD_ENV=${LD_ENV:-}
LD_ROUNDS=${LD_ROUNDS:-1}
# After the storms, while the boot is still up: 8 steady 8K streams, then one ~110K cold intrusion
# at t=55s, once without it and once with it (eval/mixedpoison55.py). That is the shape production
# actually serves - decode while somebody else's prompt arrives - which a pure storm ladder cannot
# see, and it is where section 4.53.6 measured its headline (short-request ttft -83.7%).
LD_MIX=${LD_MIX:-0}
# An arm can boot a development binary instead of the lane's production one (never by
# overwriting it: a lane may be live on that file of record).
LD_BIN=${LD_BIN:-}

KEY=$(grep -m1 '^export LEGION_API_KEY' /data/work/legion/lane.env | cut -d'"' -f2)
LANEF=$OUT/lane-$LD_ARM.env
{
  echo "source /data/work/legion/lane.env"
  echo "export LEGION_PORT=$LD_PORT"
  echo "export LEGION_GPUS=$LD_GPUS"
  echo "export LEGION_GUARD=0"
  echo "export LEGION_LONG_MICRO=$LD_MICRO"
  echo "export LEGION_DEBUG_STEP_TIMING=$LD_TIMING"
  echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $LD_TIER --conv-disk-gib 128 $LD_EXTRA\""
  if [ -n "$LD_DROP" ]; then
    echo "export LEGION_EXTRA=\"\$(python3 $SRC/eval/dropflags.py '$LD_DROP' \"\$LEGION_EXTRA\")\""
  fi
  if [ -n "$LD_ENV" ]; then echo "export $LD_ENV"; fi
  if [ -n "$LD_BIN" ]; then echo "export LEGION_BIN=$LD_BIN"; fi
} > "$LANEF"
# Mutual exclusion: two ladders share one lane pidfile and the same cards, so a later boot
# silently kills the earlier one mid-storm (measured 2026-12-02: an arm lost its last rep that
# way). Refuse to start unless both the cards and the lock are free.
# Any lane binary, not only bin-c1: an arm booted on a development build is just as much a
# tenant of these cards.
if pgrep -f "[s]erve --model" >/dev/null 2>&1 || [ -e /data/work/legion/.ladder.lock ]; then
  echo "LADDER-BUSY: an engine or another ladder is live, refusing to start" >&2
  exit 3
fi
echo $$ > /data/work/legion/.ladder.lock
trap "rm -f /data/work/legion/.ladder.lock" EXIT

say() { echo "[$(date -Iseconds)] $*"; }
LANECMD=(env "LEGION_LANE_ENV=$LANEF")
RES=$OUT/$LD_ARM.ladder.jsonl
: > "$RES"

say "ladder=$LD_ARM micro=$LD_MICRO seq='$LD_SEQ' extra='$LD_EXTRA' tier=$LD_TIER"
"${LANECMD[@]}" bash "$LANE" "$LD_CARDS" restart > "$OUT/$LD_ARM.boot" 2>&1
ok=0
for i in $(seq 1 90); do
  curl -s -m 5 "http://127.0.0.1:$LD_PORT/health" | grep -q '"status":"ok"' && { ok=1; break; }
  sleep 5
done
if [ "$ok" != 1 ]; then say "BOOT-FAIL"; echo BOOT-FAIL > "$OUT/$LD_ARM.done"; exit 1; fi

LOG=$(ls -t "$LOGD"/legion-"$LD_CARDS"-*.log | head -1)
PID=$(cat "$LOGD/lane-$LD_CARDS.pid" 2>/dev/null)
{
  echo "# ladder=$LD_ARM date=$(date -Iseconds) micro=$LD_MICRO seq='$LD_SEQ' extra='$LD_EXTRA'"
  echo "# log=$LOG"
  tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null; echo
  grep -m1 "VRAM after load" "$LOG"
  grep -m4 "memory plan part=CUDA" "$LOG"
  grep -m1 "step compute buffers" "$LOG"
  grep -m1 "prompt steps keep fewer graphs" "$LOG"
  grep -m1 "expert cache layers=" "$LOG"
  grep -m1 "KV cache: a host tier" "$LOG"
} > "$OUT/$LD_ARM.bootfacts"
if ! tr '\0' ' ' < "/proc/$PID/cmdline" | grep -q -- "--port $LD_PORT"; then
  say "WRONG-SHAPE, aborting"; echo WRONG-SHAPE > "$OUT/$LD_ARM.done"
  "${LANECMD[@]}" bash "$LANE" "$LD_CARDS" stop >/dev/null 2>&1; exit 1
fi
say "booted pid=$PID"

r=0
for rep in $(seq 1 "$LD_ROUNDS"); do
  for n in $LD_SEQ; do
    r=$((r+1))
    tag="$LD_ARM-r${rep}n${n}x${r}"
    say "storm n=$n tag=$tag"
    LB_URL="http://127.0.0.1:$LD_PORT" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test \
      CS_SEED=${CS_SEED:-20261202} python3 "$SRC/eval/coldstorm.py" "$LD_WIN" "$n" "$tag" "$LD_GEN" \
      >> "$RES" 2>&1
  done
done

cp "$LOG" "$OUT/$LD_ARM.log"
python3 "$SRC/eval/logband.py" "$OUT/$LD_ARM.log" > "$OUT/$LD_ARM.band" 2>&1
python3 "$SRC/eval/deepprobe.py" "$OUT/$LD_ARM.log" 100000 > "$OUT/$LD_ARM.deep" 2>&1
if [ "$LD_MIX" = 1 ]; then
  for mode in base poison; do
    say "mix $mode"
    LB_URL="http://127.0.0.1:$LD_PORT" LB_API_KEY="$KEY" \
      python3 "$SRC/eval/mixedpoison55.py" "$mode" >> "$RES" 2>&1
  done
  cp "$(ls -t "$LOGD"/legion-"$LD_CARDS"-*.log | head -1)" "$OUT/$LD_ARM.log"
  python3 "$SRC/eval/logband.py" "$OUT/$LD_ARM.log" > "$OUT/$LD_ARM.band" 2>&1
fi
grep -E '"errs": *[1-9]' "$RES" >/dev/null 2>&1 && say "ERRORS present in ladder"
"${LANECMD[@]}" bash "$LANE" "$LD_CARDS" stop > /dev/null 2>&1
echo ok > "$OUT/$LD_ARM.done"
say "ladder $LD_ARM finished, cards released"
