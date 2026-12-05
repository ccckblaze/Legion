#!/bin/bash
# night4 - the corrected hand of waves after S69.14 (night3 died taking the cards in the wrong order).
#
# Order, cheapest-decisive first:
#   f16  bin-hgate on an empty tier - separates "the shipped binary cannot revive" from "the full
#        513 GiB tier is what kills it". One boot, and it is the fact the production config rests on.
#   f15  the NVFP4 residency trio (fused off / staging off / profile off) - S69.12 showed the format
#        wins prefill on all 5 bands and loses 13-20 % of decode while holding 10.7 % MORE expert
#        slots, so the loss is a policy problem; these three boots name which knob.
#   f10  wall-share (ws0 control + ws45) - the aggregate multiplier, still owed from S68.
# Every arm now stops the lane before booting (night3's f15 booted against f14's leftover engine and
# all three arms died on REFUSED, cards busy). The trap restores production on any exit.
set -uo pipefail
cd /data/work/legion || exit 2
LOG=f5/run-night4.out
done_ok=0
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
cleanup() {
  if [ "$done_ok" != 1 ]; then
    say "night4: exiting without finishing - restoring production now"
    bash eval/wprod.sh restore >> "$LOG" 2>&1
  fi
  python3.11 eval/boot-archive.py 4 >> "$LOG" 2>&1
}
trap cleanup EXIT
LANE=./legion-lane.sh
"$LANE" 4 stop >> "$LOG" 2>&1; sleep 6
say "night4 start: apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)"
say "lane -> f16 (bin-hgate + empty tier: binary or tier hygiene?)"
bash eval/f16.sh >> "$LOG" 2>&1; say "f16 rc=$?"
say "lane -> f15 (NVFP4 residency: fused / staging / profile)"
bash eval/f15.sh >> "$LOG" 2>&1; say "f15 rc=$?"
if [ -x /data/work/legion/bin-ws.new ]; then
  say "lane -> f10 (wall-share ws0 + ws45)"
  F10_RESTORE=0 F10_ARMS="${F10_ARMS:-ws0 ws45}" bash eval/f10.sh >> "$LOG" 2>&1; say "f10 rc=$?"
fi
say "night4 done - restoring production"
done_ok=1
bash eval/wprod.sh restore >> "$LOG" 2>&1
