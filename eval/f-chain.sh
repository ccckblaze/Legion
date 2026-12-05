#!/bin/bash
# Chain the night's lanes: wait for the running f-series driver to finish, then take the next ones.
# The arms must never overlap (one boot per measurement), and nobody should have to babysit the
# handover at 03:00. Usage: f-chain.sh <wait-for-pid> <script> [script ...]
set -uo pipefail
cd /data/work/legion || exit 2
PID=$1; shift
LOG=/data/work/legion/f5/chain.out; : >> "$LOG"
echo "$(date +%H:%M:%S) chain: waiting for pid $PID" >> "$LOG"
while kill -0 "$PID" 2>/dev/null; do sleep 30; done
echo "$(date +%H:%M:%S) chain: pid $PID gone; queue=$*" >> "$LOG"
for s in "$@"; do
  echo "$(date +%H:%M:%S) chain: start $s" >> "$LOG"
  bash "eval/$s" >> "$LOG" 2>&1
  echo "$(date +%H:%M:%S) chain: end $s rc=$?" >> "$LOG"
done
echo "$(date +%H:%M:%S) chain: all done" >> "$LOG"
