#!/bin/bash
# R8: does micro move the *production* shape, and is 4 x 262144 cold storm PP-bound?
#
# r7 pinned a copied ranking (profiles/r7.bin) and calibrated its own first arm, so its numbers
# cannot be put next to the production ledger (123K C4 ~102-111, full window ~80-98).  R8 removes
# both defects:
#   * profile  - a fresh copy of the LIVE /data/work/expert-profile-legion.bin per arm, so every
#                arm starts from the shipped ranking and its own exit-merge stays inside its file.
#   * cold     - r7's payload cache is copied in, and the arm reuses r7's salt (the cache keys on
#                total+n+salt), so calibration never runs and `--warm 0` is really cold.  The arm
#                asserts `run_reuse` is null before it believes the number.
#   * warm     - the prewarm gate is the same 0.99 but with 8 rounds: at micro 2048 r7 stopped at
#                0.9697, which is not a steady state and made its warm column unpairable.
#
# Arms, one variable each against T2048:
#   T1024  the live configuration, re-measured with the fixture defect removed.
#   T2048  micro 2048 - r7's PP/tg winner.
#   P32    micro 2048 with --prefix-cache-states 24 -> 48.  r7's warm arms stopped at reuse 0.9697
#          = 253952 = 31 x 8192, the last `--prefix-cache-interval` point, while its T1024 arm read
#          0.9998 = 261824, the 64-block end anchor that `save_points` always offers
#          (src/engine/saved_states.rs:200).  A 261888-token prompt wants 31 spaced points plus two
#          anchors against a table of 24, so the anchor is the thing that cannot be kept; if states
#          move the ceiling, the warm column is a table-capacity story, not a micro story.
#   S4     micro 2048 with --prefill-slots 2 -> 4, the cold-storm shaping axis.
# Binary stays bin-hgate so that anything adopted is shippable without a binary bump; 7b663f7b's
# extra formation fields (`max_decoding`, `single_seq_steps`, `subgroup_steps`) are r9's job.
set -u
cd /data/work/legion || exit 1
OUTROOT=/data/work/legion/out/r8; mkdir -p "$OUTROOT"
source /data/work/legion/lane.env
KEY="${LEGION_API_KEY:-}"
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
PRODPROF=/data/work/expert-profile-legion.bin
PAY=$OUTROOT/payloads.json
PORT=8097
SALT=R7A

TAGS=(T2048 P32 S4 T1024)
MICS=(2048 2048 2048 1024)
SLOTS=(2 2 4 2)
STATES=(24 48 24 24)

[ -s "$PAY" ] || cp /data/work/legion/out/r7/payloads.json "$PAY"
[ -s "$PAY" ] || { echo "no payload cache to copy - r7 has not produced one"; exit 1; }

restore() {
  echo "=== restoring production $(date -Is)"
  unset LEGION_EXTRA LEGION_LONG_MICRO LEGION_PIPE_MIN_GROUP
  ./legion-lane.sh 4 stop 2>&1 | tail -2
  LEGION_LANE_ENV=/data/work/legion/lane.env ./legion-lane.sh 4 start 2>&1 | tail -4
  sleep 5
  echo "PROD-HEALTH http=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:8090/v1/models)"
}
trap restore EXIT

echo "=== takeover $(date -Is)"; ./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3

for k in "${!TAGS[@]}"; do
  TAG=${TAGS[$k]}; MIC=${MICS[$k]}; SLOT=${SLOTS[$k]}
  ST=${STATES[$k]}
  [ -z "${ONLY:-}" ] || { [ ",$ONLY," = ",$TAG," ] || continue; }
  LANE=$OUTROOT/lane.$TAG; O=$OUTROOT/$TAG; mkdir -p "$O"
  TIER=/data/cache/conv-tier-r8-$TAG; PROF=$OUTROOT/$TAG.bin
  cp lane.env "$LANE"
  sed -i "s#--conv-disk /data/cache/conv-tier-prod#--conv-disk $TIER#" "$LANE"
  sed -i "s#--expert-profile $PRODPROF#--expert-profile $PROF#" "$LANE"
  sed -i "s#--prefill-slots 2#--prefill-slots $SLOT#" "$LANE"
  sed -i "s/^export LEGION_PREFIX_STATES=.*/export LEGION_PREFIX_STATES=$ST/" "$LANE"
  {
    echo "export LEGION_MODEL=$UD"
    echo "export LEGION_BIN=/data/work/legion/bin-hgate"
    echo "export LEGION_DEBUG_STEP_TIMING=1"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_LONG_MICRO=$MIC"
  } >> "$LANE"
  rm -rf "$TIER"; mkdir -p "$TIER"; rm -f "$PROF"; cp "$PRODPROF" "$PROF"
  echo "=== boot $TAG micro=$MIC slots=$SLOT states=$ST $(date -Is)" | tee "$O/notes.txt"
  unset LEGION_EXTRA LEGION_LONG_MICRO
  LEGION_LANE_ENV=$LANE ./legion-lane.sh 4 start 2>&1 | tee "$O/start.txt"
  if ! grep -q HEALTH-OK "$O/start.txt"; then echo "BOOT-FAIL $TAG" | tee -a "$O/notes.txt"; break; fi
  LOG=$(sed -n 's/^start: pid [0-9]* log \([^ ]*\).*/\1/p' "$O/start.txt" | head -1)
  PID=$(sed -n 's/^start: pid \([0-9]*\) .*/\1/p' "$O/start.txt" | head -1)
  CMD=$(tr '\0' '\n' < "/proc/$PID/cmdline" 2>/dev/null)
  ok=1
  printf '%s\n' "$CMD" | grep -qxF -- "$MIC"  || { echo "ASSERT micro absent" | tee -a "$O/notes.txt"; ok=0; }
  [ "$(printf '%s\n' "$CMD" | grep -cF -- --long-pipeline-micro)" = 1 ] || { echo "ASSERT micro x2" | tee -a "$O/notes.txt"; ok=0; }
  [ "$(printf '%s\n' "$CMD" | grep -cF -- --prefill-slots)" = 1 ] || { echo "ASSERT slots x2" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- "$SLOT" || { echo "ASSERT slots=$SLOT absent" | tee -a "$O/notes.txt"; ok=0; }
  [ "$(printf '%s\n' "$CMD" | grep -cF -- --prefix-cache-states)" = 1 ] || { echo "ASSERT states x2" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- "$ST" || { echo "ASSERT states=$ST absent" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- "$TIER"  || { echo "ASSERT tier not isolated" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- "$PROF"  || { echo "ASSERT profile not pinned" | tee -a "$O/notes.txt"; ok=0; }
  printf '%s\n' "$CMD" | grep -qxF -- /data/cache/conv-tier-prod && { echo "ASSERT on PROD tier" | tee -a "$O/notes.txt"; ok=0; }
  [ "$ok" = 1 ] || { echo "=== abort $TAG $(date -Is)" | tee -a "$O/notes.txt"; break; }
  grep -aE "expert cache: long prompts" "$LOG" | tail -4 | cut -c1-118 | tee -a "$O/notes.txt"
  grep -a "^start: gpus" "$O/start.txt" | tee -a "$O/notes.txt"
  export LB_API_KEY=$KEY LEGION_API_KEY=$KEY LB_URL=http://127.0.0.1:$PORT
  export AB_URL=http://127.0.0.1:$PORT AB_MODEL=qwen3.8-flash-next-test AB_PAYLOAD_CACHE=$PAY
  export AGG_URL=http://127.0.0.1:$PORT AGG_MODEL=qwen3.8-flash-next-test AGG_OUT=$O/aggarm.jsonl
  export PS_REPS=1 SB_PORT=$PORT SB_MODEL=qwen3.8-flash-next-test SB_CPT=5.5 DETPORT=$PORT
  A=$O/arms.txt
  echo "--- cold prefill 32768 / 122880 (lone) ---" | tee "$A"
  timeout 1500 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 32768 2>&1 | tail -3 | tee -a "$A"
  timeout 2400 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 122880 2>&1 | tail -3 | tee -a "$A"
  echo "--- 4 x 262144 cold storm (payload cache hit, nothing posted) ---" | tee -a "$A"
  AB_SALT=$SALT timeout 3600 python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 0 2>&1 \
    | grep -aE '^\{|FULLWINDOW|CALIB|payload-cache|^warm ' | tail -4 | tee -a "$A"
  if grep -aq "recalibrating" "$A"; then echo "COLD-INVALID recalibrated in-arm" | tee -a "$O/notes.txt";
  elif grep -a '^{' "$A" | tail -1 | grep -q '"run_reuse": \[null, null, null, null\]'; then echo "COLD-OK cold" | tee -a "$O/notes.txt";
  else echo "COLD-CHECK run_reuse not null in the cold arm" | tee -a "$O/notes.txt"; fi
  echo "--- 4 x 262144 all-warm (reuse >= 0.99, 8 rounds) ---" | tee -a "$A"
  AB_SALT=$SALT AB_PREWARM_CACHED=0.99 AB_PREWARM_ROUNDS=8 timeout 3600 \
    python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 1 2>&1 \
    | grep -aE '^\{|FULLWINDOW|PREWARM|payload-cache|^warm ' | tail -10 | tee -a "$A"
  echo "--- 123K band: C1/C2/C4 ---" | tee -a "$A"
  timeout 2400 python3.11 aggarm.py "$TAG-123K" 122880 400 2>&1 | tail -8 | tee -a "$A"
  echo "--- single-stream tg 8/65K ---" | tee -a "$A"
  timeout 1800 python3.11 d2tg.py single 128 8 65 2>&1 | tail -3 | tee -a "$A"
  echo "--- det x3 ---" | tee -a "$A"
  timeout 900 python3.11 det3.py 2>&1 | tail -3 | tee -a "$A"
  echo "--- engine counters ---" | tee -a "$A"
  bash /data/work/legion/band.sh "$LOG" 2>/dev/null | sed -n 2,12p | tee -a "$A"
  grep -a "decode window formation" "$LOG" | tail -2 | cut -c1-240 | tee -a "$A"
  grep -a "expert cache hit_rate" "$LOG" | tail -2 | cut -c1-150 | tee -a "$A"
  echo "spill=$(grep -ac 'spill' "$LOG") stepfail=$(grep -acE 'batch step failed|status 500' "$LOG") panic=$(grep -acE 'panic|fatal' "$LOG")" | tee -a "$O/notes.txt"
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' ' | tee -a "$O/notes.txt"; echo | tee -a "$O/notes.txt"
  cp "$LOG" "$O/boot.log"
  unset LEGION_EXTRA LEGION_LONG_MICRO; LEGION_LANE_ENV=$LANE ./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3
done
echo "=== r8 done $(date -Is)"
