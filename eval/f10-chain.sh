#!/bin/bash
# Compile the wall-share branch when the lane is between waves, then run f10.
cd /data/work/legion-src-tier || exit 2
LOG=/data/work/legion/f5/run-f10.out
wait_done() { # wait_done <file> <marker> <max-min>
  local i=0; while [ $i -lt $(( $3 * 6 )) ]; do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 10; i=$((i+1)); done; return 1; }
if ! wait_done /data/work/legion/f5/summary-f8.txt "f8 done" 260; then
  echo "$(date +%H:%M:%S) F10-WAIT-TIMEOUT f8 never said done" >> "$LOG"; exit 1; fi
echo "$(date +%H:%M:%S) f8 done; building bin-ws from $(git rev-parse --abbrev-ref HEAD)@$(git rev-parse --short HEAD)" >> "$LOG"
git checkout -q wall-share 2>> "$LOG"
if ! bash eval/build-ws.sh >> "$LOG" 2>&1; then
  echo "$(date +%H:%M:%S) F10-BUILD-FAIL" >> "$LOG"; exit 2; fi
bash eval/wprod.sh snapshot >> "$LOG" 2>&1
setsid nohup env F10_RESTORE=1 bash eval/f10.sh >> "$LOG" 2>&1 < /dev/null &
echo $! > logs/.f10.pid
echo "$(date +%H:%M:%S) f10 pid=$(cat logs/.f10.pid)" >> "$LOG"
