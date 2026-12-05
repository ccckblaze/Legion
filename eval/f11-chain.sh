#!/bin/bash
# Run f11 once f10 has finished the lane.
cd /data/work/legion || exit 2
LOG=/data/work/legion/f5/run-f11.out
i=0
while [ $i -lt 900 ]; do
  grep -q "f10 done" /data/work/legion/f5/summary-f10.txt 2>/dev/null && break
  sleep 20; i=$((i+1))
done
if [ $i -ge 900 ]; then echo "$(date +%H:%M:%S) F11-WAIT-TIMEOUT" >> "$LOG"; exit 1; fi
echo "$(date +%H:%M:%S) f10 done; f11 starts" >> "$LOG"
setsid nohup bash eval/f11.sh >> "$LOG" 2>&1 < /dev/null &
echo $! > logs/.f11.pid
echo "$(date +%H:%M:%S) f11 pid=$(cat logs/.f11.pid)" >> "$LOG"
