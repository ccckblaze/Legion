#!/bin/bash
# s86b.sh - the tight mirror: price the staging tax at 4.25 windows instead of 5.
#
# S86 arm 1 (docs 59.7) fixed the number that mattered: with the host KV mirror raised from
# 3.37 to 5.0 full windows the warm 4x262144 wave went 3.85 -> 31.9 tok/s aggregate (two paired
# passes, 1% apart). But the mirror is not free: every host block needs a VRAM staging slot
# (src/model/core/state.rs:389, stage_blocks = min(tier.stage_blocks, host_blocks)), and the boot
# bill says ~3.6 expert slots lost per 1k host tokens - 9599 -> 8076 at +426k. So the sweet spot is
# the smallest mirror that still holds four windows at once, with one quarter window of slack for
# saved states and the tail of a growing row.
#
# Reads: pass 1 = the revive path out of conv-tier-s85c, pass 2 = the same wave fully resident.
# Judge on sum(ctok)/span of pass 2, and on whether the four ttfts stay even (no starved row).
cd /data/work/legion || exit 2
export PORT=8099 LEGION_HOST_BIND=127.0.0.1
export LEGION_PORT=$PORT AB_URL=http://127.0.0.1:$PORT LB_URL=http://127.0.0.1:$PORT
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
DISK="--conv-disk /data/cache/conv-tier-s85c"
echo "=== S86B start $(date -Is)  free:"; free -g | awk 'NR==2{print "  total",$2,"used",$3,"avail",$7}'
for A in "1114112 1056768 4"; do
  set -- $A
  echo "@@@@ TIGHT host=$1 budget=$2 n=$3 $(date -Is)"
  bash eval/larm.sh 4 "t$1" "--resident-window-budget $2 --kv-host-tokens $1 $DISK" "$3 $3"
  free -g | awk 'NR==2{print "  after: used",$3,"avail",$7}'
done
echo "S86B-DONE $(date -Is)"
