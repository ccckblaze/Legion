#!/bin/bash
# R8b: attribute the prefill gap between our lane and the author's 4-card record run.
#
# The record command in docs/run/ac922/qwen38-flash-next-ud-q4-k-xl-4x.md reaches 6,316 / 8,050 tok/s
# at 32K / 123K lone prefill; r8's T2048 arm reaches 2,559 / 2,822 with the same weights on the same
# box.  Every difference between the two command lines is machinery we added for concurrency and
# cold-tier revive, so the gap is either that machinery or the machine.  One boot per group, one
# group added back at a time (see eval/r8b.py for the groups), measuring only the two axes that the
# record run reports: lone cold prefill and the single-stream tg ladder.
#
# Long arms from setsid+nohup with a pidfile, never from this shell's tty; production restored on EXIT.
set -u
cd /data/work/legion || exit 1
OUTROOT=/data/work/legion/out/r8b; mkdir -p "$OUTROOT"
source /data/work/legion/lane.env
KEY="${LEGION_API_KEY:-}"
BIN=/data/work/legion/bin-hgate
PORT=8097
PIDF=$OUTROOT/engine.pid
ARMS=${ARMS:-A0 A1 A3 A2 A4 A5 A6}

restore() {
  echo "=== restoring production $(date -Is)"
  [ -f "$PIDF" ] && kill -TERM "$(cat "$PIDF")" 2>/dev/null && sleep 6
  unset LEGION_EXTRA LEGION_LONG_MICRO
  ./legion-lane.sh 4 stop 2>&1 | tail -2
  LEGION_LANE_ENV=/data/work/legion/lane.env ./legion-lane.sh 4 start 2>&1 | tail -3
  sleep 5
  echo "PROD-HEALTH http=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:8090/v1/models)"
}
trap restore EXIT

echo "=== takeover $(date -Is)"; ./legion-lane.sh 4 stop 2>&1 | tail -1; sleep 3

for ARM in $ARMS; do
  O=$OUTROOT/$ARM; mkdir -p "$O"
  export CUDA_VISIBLE_DEVICES=0,1,3,4 LEGION_DEBUG_STEP_TIMING=1 LB_API_KEY=$KEY LEGION_API_KEY=$KEY
  export LB_URL=http://127.0.0.1:$PORT AB_URL=http://127.0.0.1:$PORT SB_PORT=$PORT DETPORT=$PORT
  export AB_MODEL=qwen3.8-flash-next-test SB_MODEL=qwen3.8-flash-next-test PS_REPS=1 SB_CPT=5.5
  export AB_PAYLOAD_CACHE=/data/work/legion/out/r7/payloads.json
  echo "=== boot $ARM $(date -Is)" | tee "$O/notes.txt"
  setsid nohup python3.11 eval/r8b.py --arm "$ARM" >> "$O/boot.log" 2>&1 </dev/null &
  echo $! > "$PIDF"
  up=0
  for i in $(seq 1 60); do
    sleep 5
    [ "$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $KEY" http://127.0.0.1:$PORT/v1/models)" = 200 ] && { up=1; break; }
  done
  if [ "$up" != 1 ]; then echo "BOOT-FAIL $ARM" | tee -a "$O/notes.txt"; break; fi
  echo "HEALTH-OK $ARM $(date -Is)" | tee -a "$O/notes.txt"
  grep -aE "memory plan part=\"host\"|saved prefix-cache states|listening on" "$O/boot.log" | tail -3 | cut -c1-150 | tee -a "$O/notes.txt"
  A=$O/arms.txt
  echo "--- cold prefill 32768 / 122880 (lone) ---" | tee "$A"
  timeout 1500 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 32768 2>&1 | tail -2 | tee -a "$A"
  timeout 2400 python3.11 /data/work/legion-src-tier/eval/prefillsteps.py 122880 2>&1 | tail -2 | tee -a "$A"
  echo "--- single-stream tg 8/32/65K ---" | tee -a "$A"
  timeout 1800 python3.11 d2tg.py single 128 8 32 65 2>&1 | tail -4 | tee -a "$A"
  if [ "$ARM" = A0 ] || [ "$ARM" = A6 ]; then
    echo "--- 4 x 262144 cold storm ---" | tee -a "$A"
    AB_SALT=R7A timeout 3600 python3.11 fullwindow.py run --n 4 --gen 256 --total 262144 --warm 0 2>&1 \
      | grep -aE '^\{|FULLWINDOW|payload-cache' | tail -3 | tee -a "$A"
  fi
  echo "spill=$(grep -ac 'spills into host memory device=' "$O/boot.log") um=$(grep -ac 'out of VRAM for a step' "$O/boot.log") stepfail=$(grep -ac 'batch step failed' "$O/boot.log")" | tee -a "$O/notes.txt"
  kill -TERM "$(cat "$PIDF")" 2>/dev/null; sleep 8
done
echo "=== r8b done $(date -Is)"
