#!/bin/bash
# R7c: the comparison r7 could not make.
#
# r7's first arm calibrated the 4 x 262144 prompts inside its own boot, so its "--warm 0" storm ran
# at reuse 0.9998 - it measured a warm window, not a cold one.  From the second arm on the payload
# cache exists, nothing is posted before the measured run, and the same flag gives a genuinely cold
# storm (M2048: 693 s wall, sum_tg 25.6, tg [22.88, 0.50, 0.73, 1.52]).  Cold against warm is not a
# pair, so micro's effect on the cold storm - the axis the whole aggregate argument rests on - is
# still unmeasured.
#
# This boots the missing arm under the same conditions the later arms had: existing payloads.json,
# empty tier, pinned profile, port 8097, nothing posted before the measurement.  One number wanted:
# cold C4 sum_tg and its per-stream split, against M2048's 25.6.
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
[ -s "$PAY" ] || { echo "no payload cache at $PAY - r7 must finish first"; exit 1; }

restore() {
  echo "=== restoring production $(date -Is)"
  unset LEGION_EXTRA LEGION_LONG_MICRO
  ./legion-lane.sh 4 stop 2>&1 | tail -2
  LEGION_LANE_ENV=/data/work/legion/lane.env ./legion-lane.sh 4 start 2>&1 | tail -4
  sleep 5
  echo "PROD-HEALTH http=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:8090/v1/models)"
}
trap restore EXIT

# Only 1024 is missing: from r7's second arm on, the payload cache meant nothing was posted before
# the measured storm, so M2048/M3072/M4096 already carry a true-cold number of their own.
TAGS=(C1024)
MICS=(1024)
[ -n "${ONLY:-}" ] || ONLY=""

echo "=== takeover $(date -Is)"; unset LEGION_EXTRA LEGION_LONG_MICRO
./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3

for k in "${!TAGS[@]}"; do
  TAG=${TAGS[$k]}; MIC=${MICS[$k]}
  if [ -n "$ONLY" ] && [ "$ONLY" != "$TAG" ]; then continue; fi
  if [ -s "$OUTROOT/$TAG/arms.txt" ] && grep -q coldC4 "$OUTROOT/$TAG/arms.txt" 2>/dev/null; then
    echo "skip $TAG (already done)"; continue
  fi
  LANE=/data/work/legion/lane.env.$TAG; O=$OUTROOT/$TAG; mkdir -p "$O"
  cp lane.env "$LANE"
  sed -i "s#--conv-disk /data/cache/conv-tier-prod#--conv-disk $TIER#" "$LANE"
  sed -i "s#--expert-profile /data/work/expert-profile-legion.bin#--expert-profile $PROF#" "$LANE"
  {
    echo "# $TAG $(date -Is) true-cold C4 at micro $MIC, payloads from r7 cache, no calibration post"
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
  grep -q HEALTH-OK "$O/start.txt" || { echo "BOOT-FAIL $TAG" | tee -a "$O/notes.txt"; break; }
  LOG=$(sed -n 's/^start: pid [0-9]* log \([^ ]*\).*/\1/p' "$O/start.txt" | head -1)
  PID=$(sed -n 's/^start: pid \([0-9]*\) .*/\1/p' "$O/start.txt" | head -1)
  CMD=$(tr '\0' '\n' < "/proc/$PID/cmdline" 2>/dev/null)
  NMIC=$(printf '%s\n' "$CMD" | grep -cF -- "--long-pipeline-micro")
  printf '%s\n' "$CMD" | grep -qxF -- "$MIC" || echo "ASSERT micro=$MIC absent" | tee -a "$O/notes.txt"
  printf '%s\n' "$CMD" | grep -qxF -- "$TIER" || echo "ASSERT tier not isolated" | tee -a "$O/notes.txt"
  echo "ARGV-OK $TAG micro=$MIC occurrences=$NMIC" | tee -a "$O/notes.txt"
  export LB_API_KEY=$KEY LEGION_API_KEY=$KEY LB_URL=http://127.0.0.1:$PORT
  export AB_URL=http://127.0.0.1:$PORT AB_MODEL=qwen3.8-flash-next-test AB_PAYLOAD_CACHE=$PAY AB_SALT=R7A
  A=$O/arms.txt
  echo "--- TRUE cold: 4 x 262144, nothing posted before ---" | tee "$A"
  timeout 3000 python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 0 2>&1 \
    | grep -aE '^\{|FULLWINDOW|payload-cache|^warm ' | tail -4 | tee -a "$A"
  echo "coldC4 done $(date -Is)" >> "$A"
  echo "spill=$(grep -ac 'step compute buffer spills into host memory' "$LOG") stepfail=$(grep -ac 'batch step failed' "$LOG") lend=$(grep -ac 'expert cache lent to a long prompt' "$LOG") capped=$(grep -ac 'micro-chunks capped' "$LOG")" | tee -a "$O/notes.txt"
  grep -a "decode window formation" "$LOG" | tail -1 | tee -a "$O/notes.txt" | cut -c1-260
  cp "$LOG" "$O/boot.log"
  unset LEGION_EXTRA LEGION_LONG_MICRO; LEGION_LANE_ENV=$LANE ./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3
done
echo "=== r7c done $(date -Is)"
