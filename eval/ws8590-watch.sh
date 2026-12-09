#!/bin/bash
cd /data/work/legion || exit 2
# quiet = zero REAL (non-probe) request-done lines in the last 5 min of the 8090 boot log
while :; do
  PID=$(pgrep -f -- "serve.*--port 8090" | head -1)
  LOG=$(ls -t logs/legion-4-*.log 2>/dev/null | head -1)
  NOW=$(date -u -d "5 minutes ago" +%Y-%m-%dT%H:%M:%S)
  R=$(grep "request done" "$LOG" 2>/dev/null | grep -vc "completion_tokens=1 ")
  R5=$(grep "request done" "$LOG" 2>/dev/null | grep -v "completion_tokens=1 " | cut -c1-19 | awk -v n="$NOW" '$1>=n{c++} END{print c+0}')
  echo "$(date +%H:%M:%s) pid=${PID:-none} log=$(basename ${LOG:-none} .log | tail -c 9) req5m_real=$R5" >> f5/ws8590-watch.log
  [ -n "$PID" ] && [ "$R5" = "0" ] && break
  sleep 180
done
bash eval/p4ws.sh 131072 400 8 2 "ws85|keep" "ws90|keep" >> f5/ws8590-watch.log 2>&1
