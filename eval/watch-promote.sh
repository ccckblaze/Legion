#!/bin/bash
# watch-promote.sh - persistent sleep-poll for the bin-6323 auto-promote.
# Fires eval/promote6322.sh once the live 4-card log shows zero "request done" in 5 min.
# promote6322.sh holds its own f6/promote.lock, so double-fire is impossible.
# 7-day horizon; poll every 5 min. Run under nohup.
cd /data/work/legion || exit 2
LOG=f6/promote-autofire.log
for i in $(seq 1 2016); do
  L=$(ls -t logs/legion-4-*.log | head -1)
  C=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
  n=$(awk -v c="$C" '/request done/ && substr($0,1,19) >= c {x++} END{print x+0}' "$L")
  if [ "$n" = "0" ]; then
    echo "$(date '+%m-%d %H:%M:%S') quiet seen, firing promote" >> "$LOG"
    bash eval/promote6322.sh >> "$LOG" 2>&1
    echo "$(date '+%m-%d %H:%M:%S') promote rc=$?" >> "$LOG"
    exit 0
  fi
  if [ $((i % 72)) = "0" ]; then echo "$(date '+%m-%d %H:%M:%S') still busy (req5m=$n)" >> "$LOG"; fi
  sleep 300
done
echo "$(date '+%m-%d %H:%M:%S') horizon ended, no window" >> "$LOG"
