#!/bin/bash
# Relay: wait for pa-train to release cards 2/5, then run both F1 shapes back-to-back.
# Logs to f5/f1-relay.log; each arm's own output is tee'd alongside. setsid+nohup launch only.
set -uo pipefail
cd /data/work/legion || exit 2
echo "RELAY start $(date)" 
while pgrep -f "pa-corpus.py" >/dev/null; do sleep 30; done
echo "RELAY pa released $(date +%H:%M:%S)"
sleep 10
bash eval/f1-ladder.sh  2>&1 | tee -a f5/f1-relay.log
echo "RELAY ladder rc=$? $(date +%H:%M:%S)"
bash eval/f1-hydrate.sh 2>&1 | tee -a f5/f1-relay.log
echo "RELAY hydrate rc=$? $(date +%H:%M:%S)"
echo "RELAY end $(date)"
