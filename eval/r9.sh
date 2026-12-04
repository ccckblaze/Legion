#!/bin/bash
# R9: does a rider-aware round buy the storm more than the pipeline loses?
#
# #66: a sequence riding with a prompt samples once per step, and the step is the round
# (`micro x stages` tokens, measured 5.9 s at micro 2048 on 4 stages).  `LEGION_MICRO_ROWS=1`
# divides the round by the number of decoding rows, floored at MIN_LENT_MICRO, so riders get more
# samples a second while the prompt pays more pipeline fill and drain.  Two arms, one boot each:
#   R0  bin-rows with the env unset  - must reproduce r8's T2048 (a new binary is only trustworthy
#       against the old one on a number we already have).
#   R1  bin-rows with the env on     - the trade, measured on the same three numbers r8 reports:
#       cold C4 span / sum_tg / tg_min.  tg_min is the one that matters for a multi-agent load: it
#       is how alive the slowest session is.
# Production binary is not touched; bin-rows lives beside it until this verdict lands.
set -u
cd /data/work/legion || exit 1
OUTROOT=/data/work/legion/out/r9; mkdir -p "$OUTROOT"
source /data/work/legion/lane.env
KEY="${LEGION_API_KEY:-}"
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
PRODPROF=/data/work/expert-profile-legion.bin
PAY=/data/work/legion/out/r7/payloads.json
PORT=8097
BIN=/data/work/legion/bin-rows
[ -x "$BIN" ] || { echo "no $BIN - build micro-rows first (bash build-tier.sh bin-rows)"; exit 1; }
[ -s "$PAY" ] || { echo "no payload cache"; exit 1; }

TAGS=(R0 R1)
ROWS=(0 1)

restore() {
  echo "=== restoring production $(date -Is)"
  unset LEGION_EXTRA LEGION_LONG_MICRO LEGION_MICRO_ROWS
  ./legion-lane.sh 4 stop 2>&1 | tail -2
  LEGION_LANE_ENV=/data/work/legion/lane.env ./legion-lane.sh 4 start 2>&1 | tail -3
  sleep 5
  echo "PROD-HEALTH http=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:8090/v1/models)"
}
trap restore EXIT

echo "=== takeover $(date -Is)"; ./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3

for k in "${!TAGS[@]}"; do
  TAG=${TAGS[$k]}; RW=${ROWS[$k]}
  LANE=$OUTROOT/lane.$TAG; O=$OUTROOT/$TAG; mkdir -p "$O"
  TIER=/data/cache/conv-tier-r9-$TAG; PROF=$OUTROOT/$TAG.bin
  cp lane.env "$LANE"
  sed -i "s#--conv-disk /data/cache/conv-tier-prod#--conv-disk $TIER#" "$LANE"
  sed -i "s#--expert-profile $PRODPROF#--expert-profile $PROF#" "$LANE"
  sed -i "s/^export LEGION_LONG_MICRO=.*/export LEGION_LONG_MICRO=2048/" "$LANE"
  {
    echo "export LEGION_MODEL=$UD"
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_DEBUG_STEP_TIMING=1"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_MICRO_ROWS=$RW"
  } >> "$LANE"
  rm -rf "$TIER"; mkdir -p "$TIER"; rm -f "$PROF"; cp "$PRODPROF" "$PROF"
  echo "=== boot $TAG rows=$RW micro=2048 $(date -Is)" | tee "$O/notes.txt"
  unset LEGION_EXTRA LEGION_LONG_MICRO
  LEGION_LANE_ENV=$LANE ./legion-lane.sh 4 start 2>&1 | tee "$O/start.txt"
  grep -a "^start: gpus" "$O/start.txt" | tee -a "$O/notes.txt"
  if ! grep -q HEALTH-OK "$O/start.txt"; then echo "BOOT-FAIL $TAG" | tee -a "$O/notes.txt"; break; fi
  LOG=$(sed -n 's/^start: pid [0-9]* log \([^ ]*\).*/\1/p' "$O/start.txt" | head -1)
  PID=$(sed -n 's/^start: pid \([0-9]*\) .*/\1/p' "$O/start.txt" | head -1)
  ENVV=$(tr '\0' '\n' < "/proc/$PID/environ" 2>/dev/null | grep -E "^LEGION_MICRO_ROWS=")
  echo "$ENVV" | grep -q "=1" && [ "$RW" = 1 ] && echo "ENV-OK rows=1" | tee -a "$O/notes.txt"
  [ "$RW" = 0 ] && echo "ENV rows=$RW" | tee -a "$O/notes.txt"
  printf '%s\n' "$(tr '\0' '\n' < /proc/$PID/cmdline)" | grep -qxF -- 2048 || { echo "ASSERT micro absent" | tee -a "$O/notes.txt"; }
  export LB_API_KEY=$KEY LEGION_API_KEY=$KEY LB_URL=http://127.0.0.1:$PORT
  export AB_URL=http://127.0.0.1:$PORT AB_MODEL=qwen3.8-flash-next-test AB_PAYLOAD_CACHE=$PAY
  export PS_REPS=1 SB_PORT=$PORT SB_MODEL=qwen3.8-flash-next-test SB_CPT=5.5 DETPORT=$PORT
  A=$O/arms.txt
  echo "--- cold prefill 32768 / 122880 (lone) ---" | tee "$A"
  timeout 1500 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 32768 2>&1 | tail -2 | tee -a "$A"
  timeout 2400 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 122880 2>&1 | tail -2 | tee -a "$A"
  echo "--- 4 x 262144 cold storm ---" | tee -a "$A"
  AB_SALT=R7A timeout 3600 python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 0 2>&1 \
    | grep -aE '^\{|FULLWINDOW|payload-cache' | tail -3 | tee -a "$A"
  echo "--- 4 x 262144 all-warm (8 rounds) ---" | tee -a "$A"
  AB_SALT=R7A AB_PREWARM_CACHED=0.99 AB_PREWARM_ROUNDS=8 timeout 3600 \
    python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 1 2>&1 \
    | grep -aE '^\{|FULLWINDOW|PREWARM|payload-cache' | tail -4 | tee -a "$A"
  echo "--- round lengths seen (step timing) ---" | tee -a "$A"
  grep -ao "chunk_tokens=\[[^]]*\]" "$LOG" | sort | uniq -c | sort -rn | head -8 | tee -a "$A"
  grep -ao "step_ms=[0-9]*" "$LOG" | sort -t= -k2 -n | awk -F= '{a[n++]=$2} END{if(n)printf "step_ms n=%d p50=%.0f max=%.0f\n", n, a[int(n/2)], a[n-1]}' | tee -a "$A"
  echo "--- det x3 ---" | tee -a "$A"
  timeout 900 python3.11 det3.py 2>&1 | tail -3 | tee -a "$A"
  echo "spill=$(grep -ac 'spills into host memory device=' "$LOG") um=$(grep -ac 'out of VRAM for a step' "$LOG") stepfail=$(grep -ac 'batch step failed' "$LOG")" | tee -a "$O/notes.txt"
  cp "$LOG" "$O/boot.log"
  unset LEGION_EXTRA LEGION_LONG_MICRO LEGION_MICRO_ROWS; LEGION_LANE_ENV=$LANE ./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3
done
echo "=== r9 done $(date -Is)"
