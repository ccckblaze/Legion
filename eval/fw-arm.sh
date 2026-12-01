#!/bin/bash
# AC922 full-window survivability, one variable per boot.
#
# Why this exists: the production shape answers HTTP 500 on a *single* 261K stream. The boot
# ledger says the step's compute buffer needs 2971-3163 MiB per GPU while the memory plan leaves
# 1360-2016 MiB free, so ggml takes the unified-memory spill path, and on this box the spill
# buffer's copy dies with `cudaMemcpy: invalid argument` (the same class of failure
# src/residency/cuda/spill.rs documents for the all-host corner, which its vram_bytes==0 guard
# does not cover). The trigger is the micro-chunk size: the shape of record in the header of
# legion-lane.sh (2026-11-25, 262K C4 agg 86.2) ran `micro 1024`; production today runs
# LEGION_LONG_MICRO=4096 with --long-micro-per-stage 0, i.e. a ~4x bigger chunk buffer.
#
# One arm = one boot with exactly one thing different from /data/work/legion/lane.env, then the
# n ladder on an empty conv tier. A boot that survives n=1 continues to n=2, n=4; a boot that
# fails n=1 stops there (nothing above a single stream can survive that). The arm never touches
# the production lane: it stops its own engine at the end and leaves the cards free.
set -u
SRC=/data/work/legion-src-tier
LANE=/data/work/legion/legion-lane.sh
LOGD=/data/work/legion/logs
OUT=/data/work/legion

FW_ARM=${FW_ARM:?set FW_ARM (m1024 | m2048 | nofill | ...)}
FW_CARDS=${FW_CARDS:-4}
FW_GPUS=${FW_GPUS:-0,1,3,4}
FW_PORT=${FW_PORT:-8099}
FW_WIN=${FW_WIN:-261000}
FW_NS=${FW_NS:-"1 2 4"}
FW_GEN=${FW_GEN:-128}
FW_MICRO=${FW_MICRO:-}
FW_EXTRA=${FW_EXTRA:-}
FW_TIER=${FW_TIER:-/data/cache/conv-tier-fw}
FW_TIMING=${FW_TIMING:-}

KEY=$(grep -m1 '^export LEGION_API_KEY' /data/work/legion/lane.env | cut -d'"' -f2)
LANEF=$OUT/lane-fw-$FW_ARM.env

# The lane file is generated from the production lane.env, so an arm cannot drift from the
# adopted shape by accident: the only differences are the variables above and the empty tier.
{
  echo "source /data/work/legion/lane.env"
  echo "export LEGION_PORT=$FW_PORT"
  echo "export LEGION_GPUS=$FW_GPUS"
  echo "export LEGION_GUARD=0"
  [ -n "$FW_MICRO" ] && echo "export LEGION_LONG_MICRO=$FW_MICRO"
  # LEGION_DEBUG_STEP_TIMING=1 logs every multi-group step but only every 64th single-group one
  # (src/engine/lm.rs: `timing > 1 || groups_of_step > 1 || seen % 64 == 0`), which skews a wall
  # -time ledger toward mixed steps. 2 logs every step; an arm that reads the ledger sets it.
  [ -n "$FW_TIMING" ] && echo "export LEGION_DEBUG_STEP_TIMING=$FW_TIMING"
  echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $FW_TIER --conv-disk-gib 128 $FW_EXTRA\""
} > "$LANEF"

# A cold storm is only cold on an empty tier: the same seeded corpus revived from a previous arm
# would turn the prefill into a hydrate and the whole ladder would measure the wrong thing.
if [ "${FW_WIPE_TIER:-1}" = "1" ]; then
  echo "[$(date -Iseconds)] wiping $FW_TIER"
  rm -rf "$FW_TIER"
  mkdir -p "$FW_TIER"
fi

say() { echo "[$(date -Iseconds)] $*"; }

wait_health() {
  local i
  for i in $(seq 1 90); do
    curl -s -m 5 "http://127.0.0.1:$FW_PORT/health" | grep -q '"status":"ok"' && return 0
    sleep 5
  done
  return 1
}

# Every lane call must carry LEGION_LANE_ENV: without it the script silently boots the
# production file on 8090 with its guard, which is what the first run of this harness did.
LANECMD=(env "LEGION_LANE_ENV=$LANEF")

rm -f "$OUT/fw-$FW_ARM.done" "$OUT"/fw-$FW_ARM.n*.out
say "arm=$FW_ARM micro=${FW_MICRO:-lane} extra='$FW_EXTRA' ns='$FW_NS' win=$FW_WIN gen=$FW_GEN"
"${LANECMD[@]}" bash "$LANE" "$FW_CARDS" restart > "$OUT/fw-$FW_ARM.boot" 2>&1
if ! wait_health; then
  say "BOOT-FAIL"
  echo "BOOT-FAIL" > "$OUT/fw-$FW_ARM.done"
  "${LANECMD[@]}" bash "$LANE" "$FW_CARDS" stop > /dev/null 2>&1
  exit 1
fi

LOG=$(ls -t "$LOGD"/legion-"$FW_CARDS"-*.log | head -1)
PID=$(cat "$LOGD/lane-$FW_CARDS.pid" 2>/dev/null)
{
  echo "# arm=$FW_ARM date=$(date -Iseconds) micro=${FW_MICRO:-lane} extra='$FW_EXTRA'"
  echo "# log=$LOG"
  tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null; echo
  grep -m1 "VRAM after load" "$LOG"
  grep -m4 "memory plan part=CUDA" "$LOG"
  grep -m1 "step compute buffers" "$LOG"
  grep -m1 "expert cache layers=" "$LOG"
  grep -m1 "KV cache: a host tier" "$LOG"
} > "$OUT/fw-$FW_ARM.bootfacts"
say "booted pid=$PID $(grep -m1 'VRAM after load' "$LOG" | sed -E 's/.*free_mib=/free=/')"

# A harness that silently boots the wrong shape is worse than no harness: check the argv.
if ! tr '\0' ' ' < "/proc/$PID/cmdline" | grep -q -- "--port $FW_PORT"; then
  say "WRONG-SHAPE: pid $PID is not on port $FW_PORT, aborting the arm"
  echo "WRONG-SHAPE" > "$OUT/fw-$FW_ARM.done"
  "${LANECMD[@]}" bash "$LANE" "$FW_CARDS" stop > /dev/null 2>&1
  exit 1
fi

status_now() {
  curl -s -m 5 "http://127.0.0.1:$FW_PORT/health" 2>/dev/null | tr ',' '\n' | grep -E "state_cache|revive|blobs_" | head -12
}

for n in $FW_NS; do
  say "coldstorm n=$n"
  LB_URL="http://127.0.0.1:$FW_PORT" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test \
    CS_SEED=${CS_SEED:-20261202} python3 "$SRC/eval/coldstorm.py" "$FW_WIN" "$n" "fw-$FW_ARM-n$n" "$FW_GEN" \
    > "$OUT/fw-$FW_ARM.n$n.out" 2>&1
  cat "$OUT/fw-$FW_ARM.n$n.out"
  say "warns_need=$(grep -c 'out of VRAM for a step' "$LOG") fatal_copies=$(grep -c 'cudaMemcpy: invalid argument' "$LOG") alive=$(curl -s -m 5 "http://127.0.0.1:$FW_PORT/health" | grep -c '"ok"')"
  if grep -qE '"errs": *[1-9]' "$OUT/fw-$FW_ARM.n$n.out" 2>/dev/null; then
    say "n=$n had errors - stopping the ladder"
    break
  fi
done

cp "$LOG" "$OUT/fw-$FW_ARM.log"
python3 "$SRC/eval/logband.py" "$OUT/fw-$FW_ARM.log" > "$OUT/fw-$FW_ARM.band" 2>&1
python3 "$SRC/eval/deepprobe.py" "$OUT/fw-$FW_ARM.log" 100000 > "$OUT/fw-$FW_ARM.deep" 2>&1
status_now > "$OUT/fw-$FW_ARM.status" 2>&1
say "stopping the arm lane"
"${LANECMD[@]}" bash "$LANE" "$FW_CARDS" stop > /dev/null 2>&1
echo "ok" > "$OUT/fw-$FW_ARM.done"
say "arm $FW_ARM finished, cards released"
