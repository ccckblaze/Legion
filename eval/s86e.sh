#!/bin/bash
# s86e.sh - the concurrency ladder at the full window, on the tight mirror: does C4 multiply at all?
#
# s86c settled the shape: four groups of one sequence (the lane's own setting) beats 2x2 by 5 % and
# beats a whole four-sequence step by 12 %, so there is nothing to win by putting more rows in one
# round - at 262 144 the per-sequence work does not shrink when rows share a step. What that leaves
# unmeasured is the curve itself: today we have C4 = 33 and, from 12-09 (f5/p4b-262144-1,2,4.txt),
# C1 45.2 / C2 52.8 / C4 69-79, i.e. the old config gained 1.5-1.7x from concurrency and this one
# appears to gain 1.0x. Whether the sweet spot is now C2 or C3 instead of C4 is a production admission
# question, and the answer needs the same boot for every band.
#
# Bands run 1,2,3,4,4: each new band pays its own cold calibration and cold prefill (the harness
# prefix "Stream %d of %d" makes every n a different corpus), the last two passes are the warm C4
# anchor that has to reproduce 32.8/33.1 for the boot to be trustworthy.
cd /data/work/legion || exit 2
export PORT=8099 LEGION_HOST_BIND=127.0.0.1
export LEGION_PORT=$PORT AB_URL=http://127.0.0.1:$PORT LB_URL=http://127.0.0.1:$PORT
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
echo "=== S86E start $(date -Is)"
bash eval/larm.sh 4 "lad" "--resident-window-budget 1056768 --kv-host-tokens 1114112 --conv-disk /data/cache/conv-tier-s85c" "1 2 3 4 4"
L=$(ls -t logs/legion-4-*.log | head -1)
echo "  seqs/rows histogram ($L):"
grep -aoE "seqs=[0-9]+ rows=[0-9]+" "$L" | sort | uniq -c | sort -rn | head -6 | sed 's/^/    /'
free -g | awk 'NR==2{print "  ram: used",$3,"avail",$7}'
echo "S86E-DONE $(date -Is)"
