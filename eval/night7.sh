#!/bin/bash
# night7 - manual slot for q4smoke (night6 missed its gate by one minute), restore on any exit.
set -uo pipefail
cd /data/work/legion || exit 2
LOG=f5/run-night7.out
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
cleanup() {
  bash eval/wprod.sh restore >> "$LOG" 2>&1; say "restore rc=$?"
  python3.11 eval/boot-archive.py 4 >> "$LOG" 2>&1; say "archived rc=$?"
}
trap cleanup EXIT
say "lane -> q4smoke (bin-q4 sha $(cut -c1-8 < bin-q4.new.sha))"
bash eval/q4smoke.sh >> f5/night7-smoke.out 2>&1
say "q4smoke rc=$? (detail f5/night7-smoke.out, summary f5/summary-q4smoke.txt)"
say "night7 wave done"
