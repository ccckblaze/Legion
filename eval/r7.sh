#!/bin/bash
# R7: the one variable that decides both halves of the window.
#
# `--long-pipeline-micro` is the micro-chunk a long prompt uses while it borrows the expert cache.  Two
# rulings on this box picked opposite ends of it and each measured one axis:
#   SS453 (2026-12-01)    1024 -> 4096: a 131K C4 cold storm 830.1 -> 365.4 s (-56%), short-request ttft
#                          -83.7%, deep decode tg +69%            [prefill wins]
#   calib4 A1 (2026-12-04) 2048 -> 1024: 4-card full-window sum_tg 97.8 vs 91.1 (+7.4%), 123K band ties
#                          [steady decode wins]
# The live lane sits at 1024, and the same lane reads 1781 tok/s cold prefill against the author's
# 4-card record of 6,271-8,085 at micro 3072 (docs/run/ac922/qwen38-flash-next-ud-q4-k-xl-4x.md).  The PP
# half of the "PP may yield" bargain is therefore being paid at a rate nobody has measured against TG.
#
# This sweep reads four axes in one boot from the same prompt bytes: cold prefill 32768/122880 (lone, the
# author's own two points), 4 x 262144 cold storm, 4 x 262144 all-warm (reuse >= 0.99 asserted), the
# single-stream depth ladder, and det x3.  `--long-micro-per-stage 0` stays as the lane sets it so micro is
# the only thing that moves (MIN_MICRO=2048 would clamp micro_for() back otherwise - lm.rs:1598).
#
# micro moves through LEGION_LONG_MICRO, not LEGION_EXTRA: legion-lane.sh:45 reads that variable and
# :228 emits `--long-pipeline-micro "$LONG_MICRO"` into the base argv, so appending the flag to EXTRA
# would put it in the command line twice.  The arm lane copies the production lane, which sets it to
# 1024 at lane.env:98, so the copy has to be overwritten after the fact - hence the append here rather
# than a sed of the existing line: last assignment wins when lane.sh sources the file.
#
# Payloads calibrate once and are reused through eval/fullwindow.py's AB_PAYLOAD_CACHE: calibration is the
# slow half and is deterministic in the salt, so every arm measures one prompt set.
set -u
cd /data/work/legion || exit 1
OUTROOT=/data/work/legion/out/r7; mkdir -p "$OUTROOT"
source /data/work/legion/lane.env
KEY="${LEGION_API_KEY:-}"
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
TIER=/data/cache/conv-tier-r7
PROF=/data/work/profiles/r7.bin
PAY=$OUTROOT/payloads.json
PORT=8097

TAGS=(M1024 M2048 M3072 M4096)
MICS=(1024 2048 3072 4096)

restore() {
  echo "=== restoring production $(date -Is)"
  unset LEGION_EXTRA LEGION_LONG_MICRO
  ./legion-lane.sh 4 stop 2>&1 | tail -2
  LEGION_LANE_ENV=/data/work/legion/lane.env ./legion-lane.sh 4 start 2>&1 | tail -4
  sleep 5
  echo "PROD-HEALTH http=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $KEY" http://127.0.0.1:8090/v1/models)"
}
trap restore EXIT

echo "=== takeover $(date -Is)"; unset LEGION_EXTRA LEGION_LONG_MICRO
./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3

for k in "${!TAGS[@]}"; do
  TAG=${TAGS[$k]}; MIC=${MICS[$k]}
  LANE=/data/work/legion/lane.env.$TAG; O=$OUTROOT/$TAG; mkdir -p "$O"
  cp lane.env "$LANE"
  sed -i "s#--conv-disk /data/cache/conv-tier-prod#--conv-disk $TIER#" "$LANE"
  sed -i "s#--expert-profile /data/work/expert-profile-legion.bin#--expert-profile $PROF#" "$LANE"
  {
    echo "# $TAG $(date -Is) single-variable sweep: --long-pipeline-micro $MIC"
    echo "export LEGION_MODEL=$UD"
    echo "export LEGION_BIN=/data/work/legion/bin-hgate"
    echo "export LEGION_DEBUG_STEP_TIMING=1"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_LONG_MICRO=$MIC"
  } >> "$LANE"
  rm -rf "$TIER"; mkdir -p "$TIER"
  cp /data/work/profiles/r5pair.bin "$PROF"
  echo "=== boot $TAG micro=$MIC $(date -Is)" | tee "$O/notes.txt"
  unset LEGION_EXTRA LEGION_LONG_MICRO
  LEGION_LANE_ENV=$LANE ./legion-lane.sh 4 start 2>&1 | tee "$O/start.txt"
  if ! grep -q HEALTH-OK "$O/start.txt"; then
    echo "BOOT-FAIL $TAG" | tee -a "$O/notes.txt"
    break
  fi
  LOG=$(sed -n 's/^start: pid [0-9]* log \([^ ]*\).*/\1/p' "$O/start.txt" | head -1)
  PID=$(sed -n 's/^start: pid \([0-9]*\) .*/\1/p' "$O/start.txt" | head -1)
  CMD=$(tr '\0' '\n' < "/proc/$PID/cmdline" 2>/dev/null)
  ok=1
  printf '%s\n' "$CMD" | grep -qxF -- "$MIC"                 || { echo "ASSERT micro=$MIC absent" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- "--long-micro-per-stage" || { echo "ASSERT per-stage absent" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- "$TIER"                 || { echo "ASSERT tier not isolated" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- "$PROF"                 || { echo "ASSERT profile not pinned" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- /data/cache/conv-tier-prod && { echo "ASSERT on PROD tier" | tee -a "$O/notes.txt"; ok=0; }
  [ "$ok" = 1 ] || { echo "=== abort $TAG $(date -Is)" | tee -a "$O/notes.txt"; break; }
  NMIC=$(printf '%s\n' "$CMD" | grep -cF -- "--long-pipeline-micro")
  [ "$NMIC" = 1 ] || echo "ASSERT micro flag appears $NMIC times, expected 1" | tee -a "$O/notes.txt"
  echo "ARGV-OK $TAG micro=$MIC occurrences=$NMIC" | tee -a "$O/notes.txt"
  grep -aE "expert cache: long prompts" "$LOG" | tail -4 | cut -c1-118 | tee -a "$O/notes.txt"
  grep -aE "weights per stage" "$LOG" | tail -1 | cut -c1-200 | tee -a "$O/notes.txt"
  export LB_API_KEY=$KEY LEGION_API_KEY=$KEY LB_URL=http://127.0.0.1:$PORT
  export AB_URL=http://127.0.0.1:$PORT AB_MODEL=qwen3.8-flash-next-test AB_PAYLOAD_CACHE=$PAY
  export PS_REPS=1 SB_PORT=$PORT SB_MODEL=qwen3.8-flash-next-test SB_CPT=5.5 DETPORT=$PORT
  A=$O/arms.txt
  echo "--- cold prefill 32768 / 122880 (lone) ---" | tee "$A"
  timeout 1500 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 32768 2>&1 | tail -3 | tee -a "$A"
  timeout 2400 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 122880 2>&1 | tail -3 | tee -a "$A"
  echo "--- STANDARD: 4 x 262144 cold storm (nothing warm) ---" | tee -a "$A"
  AB_SALT=R7A timeout 3000 python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 0 2>&1 \
    | grep -aE '^\{|FULLWINDOW|CALIB|payload-cache|^warm ' | tail -4 | tee -a "$A"
  echo "--- STANDARD: 4 x 262144 all-warm (reuse >= 0.99) ---" | tee -a "$A"
  AB_SALT=R7A AB_PREWARM_CACHED=0.99 AB_PREWARM_ROUNDS=4 timeout 3000 \
    python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 1 2>&1 \
    | grep -aE '^\{|FULLWINDOW|PREWARM|payload-cache|^warm ' | tail -10 | tee -a "$A"
  echo "--- single-stream tg by depth 8/32/65K ---" | tee -a "$A"
  timeout 1800 python3.11 d2tg.py single 128 8 32 65 2>&1 | tail -4 | tee -a "$A"
  echo "--- det x3 (self-consistency across arms) ---" | tee -a "$A"
  timeout 900 python3.11 det3.py 2>&1 | tail -3 | tee -a "$A"
  echo "--- engine counters ---" | tee -a "$A"
  bash /data/work/legion/band.sh "$LOG" 2>/dev/null | sed -n 2,12p | tee -a "$A"
  grep -a "decode window formation" "$LOG" | tail -2 | cut -c1-150 | tee -a "$A"
  grep -a "expert cache hit_rate" "$LOG" | tail -2 | cut -c1-150 | tee -a "$A"
  echo "crash-hits=$(grep -acE 'spill|status 500|invalid argument|panic|fatal' "$LOG")" | tee -a "$O/notes.txt"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ' | tee -a "$O/notes.txt"; echo | tee -a "$O/notes.txt"
  cp "$LOG" "$O/boot.log"
  unset LEGION_EXTRA LEGION_LONG_MICRO; LEGION_LANE_ENV=$LANE ./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3
done
echo "=== r7 done $(date -Is)"
