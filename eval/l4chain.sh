#!/bin/bash
# 4-card loop-tax pair on bin-ljprobe, exclusive 8099 with 8090 stopped, fresh tiers.
# B1 = production shape minus all drafting, no loop.  B2 = B1 + loop t2 + needledeep cliff check.
# Ends by restoring the production lane verbatim from lane.env.
set -uo pipefail
cd /data/work/legion || exit 9
OUT=f5/l4; mkdir -p "$OUT"
KEY=$(cat eval/.ljkey 2>/dev/null || echo "sk-lm-yV9kn5x2:dOoZ2z9WRL8F3K4mjZvP")
run(){ echo "=== $* $(date +%T)"; }

LEGION_LANE_ENV=/data/work/legion/lane-devl4-b1.env ./legion-lane.sh 4 restart >"$OUT/boot-b1.log" 2>&1 || { echo B1-BOOTFAIL; tail -20 "$OUT/boot-b1.log"; exit 6; }
sleep 20; run "b1 up"
PORT=8099 ./eval/6cap.sh 1 512 >"$OUT/b1-fw1.log" 2>&1; run "b1 fw1 done"
PORT=8099 ./eval/6cap.sh 2 512 >"$OUT/b1-fw2.log" 2>&1; run "b1 fw2 done"
LEGION_LANE_ENV=/data/work/legion/lane-devl4-b1.env ./legion-lane.sh 4 stop >/dev/null 2>&1
cp -f "$(ls -t logs/legion-4-*.log | head -1)" "$OUT/engine-b1.log"
sleep 10

LEGION_LANE_ENV=/data/work/legion/lane-devl4-b2.env ./legion-lane.sh 4 restart >"$OUT/boot-b2.log" 2>&1 || { echo B2-BOOTFAIL; tail -20 "$OUT/boot-b2.log"; exit 6; }
sleep 20; run "b2 up"
grep -m1 "looped core\|loop share" "$(ls -t logs/legion-4-*.log | head -1)" | cut -c1-140
PORT=8099 ./eval/6cap.sh 1 512 >"$OUT/b2-fw1.log" 2>&1; run "b2 fw1 done"
PORT=8099 ./eval/6cap.sh 2 512 >"$OUT/b2-fw2.log" 2>&1; run "b2 fw2 done"
AGG_URL=http://127.0.0.1:8099 LB_API_KEY=$KEY DTOK=512 FRACS=0.25,0.5 timeout 2400 python3.11 -u eval/needledeep2.py l4b2 262144 >"$OUT/b2-needle.log" 2>&1; run "b2 needle rc=$?"
LEGION_LANE_ENV=/data/work/legion/lane-devl4-b2.env ./legion-lane.sh 4 stop >/dev/null 2>&1
cp -f "$(ls -t logs/legion-4-*.log | head -1)" "$OUT/engine-b2.log"
sleep 10

./legion-lane.sh 4 restart >"$OUT/boot-prod-back.log" 2>&1 && run "prod restart rc=$?"
sleep 15
curl -s -o /dev/null -w "PROD-8090 %{http_code}\n" -m 10 http://127.0.0.1:8090/health
echo L4CHAIN-DONE $(date +%T)
