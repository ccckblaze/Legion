#!/bin/bash
# s86hchain.sh - VRAM KV arm between the ladder and the quality gate.
cd /data/work/legion || exit 2
while pgrep -f "eval/s86e.sh" >/dev/null 2>&1; do sleep 20; done
echo "HCHAIN-START $(date -Is)"
bash eval/s86h.sh
echo "HCHAIN-KVV-END $(date -Is)"
bash eval/s85q.sh
echo "HCHAIN-END $(date -Is)"
