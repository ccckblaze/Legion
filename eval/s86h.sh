#!/bin/bash
# s86h.sh - put the VRAM KV pool back: the loop promotion cut it 262 144 -> 196 608 (0.75 window).
#
# 59.9: that cut bought 448 MiB per card and, together with the mirror cut, is why four full windows
# stopped fitting. The mirror is now restored (1 114 112 = 4.25 windows); this arm asks whether the
# VRAM half of the same cut also costs decode. Four rows in a window stream their KV from the host
# mirror (host-wait was 26 % of the window in 57's bill); one more quarter window of VRAM pool is
# ~230 expert slots on the measured staging slope, which is 2.6 % of 8 779.
#
# Bands: 262 144 (1.0 window, the pre-loop value) and 327 680 (1.25) - the second one also prices the
# VRAM ceiling, since the tight arm's peak was 13 805 MiB against 16 384.
cd /data/work/legion || exit 2
export PORT=8099 LEGION_HOST_BIND=127.0.0.1
export LEGION_PORT=$PORT AB_URL=http://127.0.0.1:$PORT LB_URL=http://127.0.0.1:$PORT
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
BASE="--resident-window-budget 1056768 --kv-host-tokens 1114112 --conv-disk /data/cache/conv-tier-s85c"
for A in "k262144 --kv-cache-tokens 262144" "k327680 --kv-cache-tokens 327680"; do
  set -- $A
  TAG=$1; shift
  echo "@@@@ KVV $TAG $* $(date -Is)"
  bash eval/larm.sh 4 "$TAG" "$BASE $* " "4 4" || echo "$TAG BOOT-OR-RUN-FAIL"
  free -g | awk 'NR==2{print "  ram: used",$3,"avail",$7}'
done
echo "S86H-DONE $(date -Is)"
