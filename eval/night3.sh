#!/bin/bash
# night3 - the takeover after f11 closed the capacity premise (AC922 S69.10).
#
# Why this order: the user's open question is the UD vs NVFP4 gap at the 4-card production shape, and
# R5q proved the mechanism only on 2 cards, where the delivery argument is WEAKEST - so f13 goes first.
# f12b then bisects the deep-revive failure across the two surviving hypotheses (the 512 GiB tier cap
# vs the binary's save predicate) with one empty-tier arm. f10 last, because wall-share is the
# aggregate multiplier and its acceptance line (others>=2 median >= 15) is a code question that
# outlives tonight either way.
#
# The lane is the user's production between waves: every exit path restores it.
set -uo pipefail
cd /data/work/legion || exit 2
LOG=f5/run-night3.out
done_ok=0
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
cleanup() {
  if [ "$done_ok" != 1 ]; then
    say "night3: exiting without finishing - restoring production now"
    bash eval/wprod.sh restore >> "$LOG" 2>&1
  fi
}
trap cleanup EXIT
# The lane script lives at the root, not in eval/ (S69.10: night3's first attempt "stopped" nothing,
# each boot then died on `REFUSED, cards busy`, and the wave reported an rc instead of a number).
LANE=./legion-lane.sh
stoplane() {
  local i free
  "$LANE" 4 stop >> "$LOG" 2>&1; sleep 8
  for i in 1 2 3 4 5 6 7 8 9 10; do
    free=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
    [ "$free" = 0 ] && { say "lane down, cards free"; return 0; }
    sleep 5
  done
  say "FATAL cards still busy after stop: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"
  return 1
}
say "night3: lane takeover (4 cards, authorized to 08:00)"
stoplane || exit 3
bash eval/wprod.sh snapshot >> "$LOG" 2>&1
say "lane -> f13 (NVFP4 vs UD at the 4-card production shape)"
F13_ARMS="${F13_ARMS:-ud nvf}" F13_BOOTS="${F13_BOOTS:-1}" bash eval/f13.sh >> "$LOG" 2>&1; say "f13 rc=$?"
say "lane -> f12b (deep revive: tier cap vs binary, bisected)"
F12_ARMS="${F12_ARMS:-a b c}" bash eval/f12b.sh >> "$LOG" 2>&1; say "f12b rc=$?"
if [ -x /data/work/legion/bin-ws.new ]; then
  say "lane -> f10 (wall-share arms)"
  F10_RESTORE=0 F10_ARMS="${F10_ARMS:-ws0 ws45}" bash eval/f10.sh >> "$LOG" 2>&1; say "f10 rc=$?"
fi
say "night3 stage done"
done_ok=1
