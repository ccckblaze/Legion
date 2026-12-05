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
# The build goes first, in the gap between waves. The main line is already merged into wall-share
# (3012c3e), so this is an incremental compile of one crate plus a link, not a cold build - a
# quarter of an hour of an idle lane is cheap next to discovering at 04:00 that the patch does not
# typecheck, because f11 then runs while there is still time to fix it.
# S69.6 kills the il72 pass that was queued here: decode_interleave() is compiled with .min(16), so
# IL=48 and IL=72 are the SAME arm as IL=16 (measured: identical rider band 3.0-3.6 and identical
# +7.3 % cold queue). The counted knob cannot reach the acceptance band by construction; only the
# budgeted one can (wall_rounds is capped at DECODE_WALL_ROUNDS=2048 and share at 90), so the lane's
# time goes to f11 instead of to a third copy of il16.
say "lane quiet -> building bin-ws (wall-share, incremental)"
bash /data/work/legion-src-tier/eval/build-ws.sh >> "$LOG" 2>&1
brc=$?; say "build rc=$brc sha=$(cut -c1-8 /data/work/legion/bin-ws.new.sha 2>/dev/null)"
say "lane -> f11 (capacity arms, bitwise: only the memory flags move)"
F11_RESTORE=0 bash eval/f11.sh >> "$LOG" 2>&1; say "f11 rc=$?"
if [ $brc -ne 0 ] || [ ! -x /data/work/legion/bin-ws.new ]; then
  say "NIGHT: bin-ws.new missing, skipping f10; restoring production"; bash eval/wprod.sh restore >> "$LOG" 2>&1; exit 2; fi
bash eval/wprod.sh snapshot >> "$LOG" 2>&1
F10_RESTORE=1 bash eval/f10.sh >> "$LOG" 2>&1; say "f10 rc=$?"
say "night done"
