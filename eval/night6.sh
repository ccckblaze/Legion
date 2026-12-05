#!/bin/bash
# night6 - the Qwen4-35B-A3B-NVFP4 capability smoke, slotted after night5.
# Production is restored on ANY exit (the smoke boots on the prod cards).
set -uo pipefail
cd /data/work/legion || exit 2
LOG=f5/run-night6.out
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
cleanup() {
  bash eval/wprod.sh restore >> "$LOG" 2>&1; say "restore rc=$?"
  python3.11 eval/boot-archive.py 4 >> "$LOG" 2>&1; say "archived rc=$?"
}
trap cleanup EXIT
# gate on night5 reaching a terminal marker in its own log (a process pattern would match the
# zombie launcher wrapper and never clear)
for i in $(seq 1 120); do
  grep -qaE "night5 done|night5: incomplete" f5/run-night5.out 2>/dev/null && break
  sleep 30
done
grep -qaE "night5 done|night5: incomplete" f5/run-night5.out 2>/dev/null || { say "night5 unfinished after 60 min - bailing"; exit 6; }
say "night5 finished; settling 120s for its restore/archive tail"
sleep 120
say "gate clear: apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) health8090=$(curl -s -m 3 -o /dev/null -w %{http_code} http://127.0.0.1:8090/health)"
say "lane -> q4smoke (bin-q4 sha $(cut -c1-8 < bin-q4.new.sha), HF checkpoint, strip spec-draft/expert-profile/mmproj, STAGE=0)"
bash eval/q4smoke.sh >> f5/night6-smoke.out 2>&1
say "q4smoke rc=$? (detail f5/night6-smoke.out, summary f5/summary-q4smoke.txt)"
say "night6 wave done"
