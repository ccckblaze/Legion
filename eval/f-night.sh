#!/bin/bash
# The night's queue, retargeted by S69.2.
#
# The capacity ticket (f11) is the one that can put the warm production aggregate back - Dec-4's A1
# calibration held 4 full windows at sum_tg 97.8 on the SAME flags today's f9 collapsed on, and the
# difference is that a 5th chain had arrived and 1179648 host tokens is only 4.5 windows. It needs no
# compile. The old queue put it behind a cargo build and behind f10; this one runs it first.
#
# Order: f8 (in flight) -> f11 (bin-hgate, no compile) -> build bin-ws -> f10 -> restore.
# Discipline kept: one boot per measurement, and cargo never runs beside a bench arm.
set -uo pipefail
cd /data/work/legion || exit 2
LOG=/data/work/legion/f5/run-night.out
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
wait_done() { # wait_done <file> <marker> <max-min>
  local i=0
  while [ $i -lt $(( $3 * 6 )) ]; do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 10; i=$((i+1)); done
  return 1; }
if ! wait_done f5/summary-f8.txt "f8 done" 300; then
  say "NIGHT: f8 never said done; restoring production and stopping"; bash eval/wprod.sh restore >> "$LOG" 2>&1; exit 1; fi
say "f8 done -> f11 (capacity arms, no compile)"
F11_RESTORE=0 bash eval/f11.sh >> "$LOG" 2>&1; say "f11 rc=$?"
say "lane quiet -> building bin-ws (wall-share)"
if ! bash /data/work/legion-src-tier/eval/build-ws.sh >> "$LOG" 2>&1; then
  say "NIGHT-BUILD-FAIL; restoring production and stopping"; bash eval/wprod.sh restore >> "$LOG" 2>&1; exit 2; fi
say "bin-ws.new sha=$(cut -c1-8 /data/work/legion/bin-ws.new.sha 2>/dev/null) -> f10"
bash eval/wprod.sh snapshot >> "$LOG" 2>&1
F10_RESTORE=1 bash eval/f10.sh >> "$LOG" 2>&1; say "f10 rc=$?"
say "night done"
