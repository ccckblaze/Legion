#!/bin/bash
# R10: can `--prefix-cache-interval 8192 -> 32768` claw back the states tax A8 pinned
# (lone cold PP 4597/6175 -> 2687/3056 from that one flag) without giving up the warm path?
# One arm on the production shape, and - the thing r8/r8b deliberately lacked - a COPY of the
# live conv tier, so the follow-up rounds resume the way production's do.
set -u
cd /data/work/legion || exit 1
OUTROOT=/data/work/legion/out/r10; mkdir -p "$OUTROOT"
source /data/work/legion/lane.env
KEY="${LEGION_API_KEY:-}"
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
PRODPROF=/data/work/expert-profile-legion.bin
PAY=/data/work/legion/out/r7/payloads.json
PORT=8097
TAG=I32
O=$OUTROOT/$TAG; LANE=$OUTROOT/lane.$TAG; TIER=/data/cache/conv-tier-r10; PROF=$OUTROOT/$TAG.bin
mkdir -p "$O"

restore() {
  echo "=== restoring production $(date -Is)"
  unset LEGION_EXTRA LEGION_LONG_MICRO LEGION_PREFIX_INTERVAL
  ./legion-lane.sh 4 stop 2>&1 | tail -2
  LEGION_LANE_ENV=/data/work/legion/lane.env ./legion-lane.sh 4 start 2>&1 | tail -3
  sleep 5
  echo "PROD-HEALTH http=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:8090/v1/models)"
}
trap restore EXIT

echo "=== takeover $(date -Is)"; ./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3
echo "=== tier copy $(date -Is)"; rm -rf "$TIER"; cp -a /data/cache/conv-tier-prod "$TIER"
echo "tier-copy-done $(date -Is) du=$(du -s --block-size=G "$TIER" | cut -f1)G" | tee "$O/notes.txt"
cp lane.env "$LANE"
sed -i "s#--conv-disk /data/cache/conv-tier-prod#--conv-disk $TIER#" "$LANE"
sed -i "s#--expert-profile $PRODPROF#--expert-profile $PROF#" "$LANE"
{
  echo "export LEGION_MODEL=$UD"
  echo "export LEGION_BIN=/data/work/legion/bin-hgate"
  echo "export LEGION_DEBUG_STEP_TIMING=1"
  echo "export LEGION_PORT=$PORT"
  echo "export LEGION_PREFIX_INTERVAL=32768"
} >> "$LANE"
rm -f "$PROF"; cp "$PRODPROF" "$PROF"
echo "=== boot $TAG interval=32768 $(date -Is)" | tee -a "$O/notes.txt"
unset LEGION_EXTRA
LEGION_LANE_ENV=$LANE ./legion-lane.sh 4 start 2>&1 | tee "$O/start.txt"
grep -a "^start: gpus" "$O/start.txt" | tee -a "$O/notes.txt"
if ! grep -q HEALTH-OK "$O/start.txt"; then echo "BOOT-FAIL $TAG" | tee -a "$O/notes.txt"; exit 1; fi
LOG=$(sed -n 's/^start: pid [0-9]* log \([^ ]*\).*/\1/p' "$O/start.txt" | head -1)
PID=$(sed -n 's/^start: pid \([0-9]*\) .*/\1/p' "$O/start.txt" | head -1)
CMD=$(tr '\0' '\n' < "/proc/$PID/cmdline")
printf '%s\n' "$CMD" | grep -qxF -- 32768 || { echo "ASSERT interval absent" | tee -a "$O/notes.txt"; exit 1; }
printf '%s\n' "$CMD" | grep -qxF -- "$TIER" || { echo "ASSERT tier not the copy" | tee -a "$O/notes.txt"; exit 1; }
printf '%s\n' "$CMD" | grep -qxF -- /data/cache/conv-tier-prod && { echo "ASSERT on PROD tier" | tee -a "$O/notes.txt"; exit 1; }
grep -aE "expert cache: long prompts" "$LOG" | tail -4 | cut -c1-118 | tee -a "$O/notes.txt"
export LB_API_KEY=$KEY LEGION_API_KEY=$KEY LB_URL=http://127.0.0.1:$PORT
export AB_URL=http://127.0.0.1:$PORT AB_MODEL=qwen3.8-flash-next-test AB_PAYLOAD_CACHE=$PAY
export AGG_URL=http://127.0.0.1:$PORT AGG_MODEL=qwen3.8-flash-next-test AGG_OUT=$O/aggarm.jsonl
export PS_REPS=1 SB_PORT=$PORT SB_MODEL=qwen3.8-flash-next-test SB_CPT=5.5 DETPORT=$PORT
A=$O/arms.txt
echo "--- cold prefill 32768 / 122880 (lone) ---" | tee "$A"
timeout 1500 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 32768 2>&1 | tail -2 | tee -a "$A"
timeout 2400 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 122880 2>&1 | tail -2 | tee -a "$A"
echo "--- 4 x 262144 cold storm ---" | tee -a "$A"
AB_SALT=R7A timeout 3600 python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 0 2>&1 \
  | grep -aE '^\{|FULLWINDOW|payload-cache' | tail -3 | tee -a "$A"
echo "--- 4 x 262144 all-warm (reuse >= 0.99, 8 rounds) ---" | tee -a "$A"
AB_SALT=R7A AB_PREWARM_CACHED=0.99 AB_PREWARM_ROUNDS=8 timeout 3600 \
  python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 1 2>&1 \
  | grep -aE '^\{|FULLWINDOW|PREWARM|payload-cache|^warm ' | tail -10 | tee -a "$A"
echo "--- 123K band: C1/C2/C4 ---" | tee -a "$A"
timeout 2400 python3.11 aggarm.py "$TAG-123K" 122880 400 2>&1 | tail -8 | tee -a "$A"
echo "--- single-stream tg 8/32/65K ---" | tee -a "$A"
timeout 1800 python3.11 d2tg.py single 128 8 32 65 2>&1 | tail -4 | tee -a "$A"
echo "--- det x3 ---" | tee -a "$A"
timeout 900 python3.11 det3.py 2>&1 | tail -3 | tee -a "$A"
grep -a "decode window formation" "$LOG" | tail -2 | cut -c1-240 | tee -a "$A"
grep -a "expert cache hit_rate" "$LOG" | tail -2 | cut -c1-150 | tee -a "$A"
echo "spill=$(grep -ac 'spills into host memory device=' "$LOG") um=$(grep -ac 'out of VRAM for a step' "$LOG") stepfail=$(grep -acE 'batch step failed|status 500' "$LOG") panic=$(grep -acE 'panic|fatal' "$LOG")" | tee -a "$O/notes.txt"
cp "$LOG" "$O/boot.log"
echo "=== r10 done $(date -Is)"
