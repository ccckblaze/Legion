#!/bin/bash
# night2 - take the lane over from f-night once f11's h15 arm has its n=4 number.
#
# S69.9: h15 falsified its own premise. With the KV pool at 7.0 full windows (kv_pool_tokens=1824256,
# host tier 1572864) four chains totalling 4.0 windows were prefilled in the boot and every warm
# replay came back `cached_tokens=0` at 236-253 s - a whole cold prefill. The 1179648 arm behaved the
# same way, and the disk census shows the mechanism: a hybrid model may only resume a prefix at a
# depth where a STATE sidecar exists, and `states/` took no new entries during this boot (the freshest
# were 22:41, from the previous wave's bin-instr.new boot). So `--kv-host-tokens` is not the lever:
# the remaining f11 arms (hauto, b5, b4) would only re-measure a non-cause, and n=5 reads a tier
# behaviour that the same boot already showed is broken. The lane goes to f12 (which binary writes the
# sidecars), f10 (the wall-share patch - the aggregate multiplier), then f13 (the NVFP4 4-card A/B).
set -uo pipefail
cd /data/work/legion || exit 2
LOG=f5/run-night2.out
done_ok=0
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$LOG"; }
cleanup() {
  if [ "$done_ok" != 1 ]; then
    say "night2: exiting without finishing - restoring production now"
    bash eval/wprod.sh restore >> "$LOG" 2>&1
  fi
}
trap cleanup EXIT
for i in $(seq 1 240); do grep -q "RESULT n=4" f5/summary-f11.txt 2>/dev/null && break; sleep 10; done
grep -q "RESULT n=4" f5/summary-f11.txt 2>/dev/null || { say "night2: h15 never produced n=4, leaving the queue alone"; done_ok=1; exit 1; }
say "h15 n=4 landed - taking the lane from f11"
sleep 20
pkill -f "eval/f-night.sh" 2>/dev/null; sleep 1
pkill -f "eval/f11.sh" 2>/dev/null; sleep 2
bash eval/legion-lane.sh 4 stop >> "$LOG" 2>&1; sleep 5
cp f5/summary-f11.txt f5/summary-f11-h15.txt
for f in "f5/h15-n4 --n 4" "f5/h15-n5 --n 5"; do
  python3.11 eval/fw-harvest.py $f --write 2>&1 | tail -2 | sed 's/^/   /' | tee -a "$LOG"
done
bash eval/wprod.sh snapshot >> "$LOG" 2>&1
say "lane -> f12 (the same-boot revive, bisected by binary)"
F12_ARMS="${F12_ARMS:-a b c}" bash eval/f12.sh >> "$LOG" 2>&1; say "f12 rc=$?"
if [ -x /data/work/legion/bin-ws.new ]; then
  say "lane -> f10 (wall-share arms, on the current tree)"
  F10_RESTORE=0 F10_ARMS="${F10_ARMS:-ws0 ws5 ws20 ws45}" bash eval/f10.sh >> "$LOG" 2>&1; say "f10 rc=$?"
fi
say "lane -> f13 (NVFP4 vs UD at the 4-card production shape)"
F13_ARMS="${F13_ARMS:-ud nvf}" F13_BOOTS="${F13_BOOTS:-1 2}" bash eval/f13.sh >> "$LOG" 2>&1; say "f13 rc=$?"
say "night2 stage1 done"
done_ok=1
