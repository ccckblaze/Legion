#!/bin/bash
# tqgatep.sh <label> <off|v-tq4> - the quality pair for the PORTED tier-tq binary.
# Same gate list as eval/tqgate.sh (det x3 + NIAH multi-depth + revive divergence cells),
# but on bin-tq (coinit base), so the flag set is the coinit one (wb_tqp.env) instead of
# the coldtier subset. dev lane 2 (cards 2/5), port 8096, fresh tier dir per arm.
set -uo pipefail
LABEL=$1
CODEC=$2
D=/data/work/legion
BIN=$D/bin-tq
PORT=8096
TIER=/data/cache/conv-tier-tqp-$LABEL
OUT=$D/f5/tqgatep/$LABEL
rm -rf "$OUT" "$TIER"; mkdir -p "$OUT" "$TIER"
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
echo "== arm $LABEL codec=$CODEC bin=$(sha256sum $BIN | cut -c1-12) $(date -Is)" > $OUT/head.txt
LEGION_ARM="--conv-disk-codec $CODEC --conv-disk $TIER" LEGION_LANE_ENV=$D/wb_tqp.env $D/legion-lane.sh 2 restart | tail -2 >> $OUT/head.txt
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:$PORT/health >/dev/null 2>&1 && break; sleep 5; done
L=$(ls -t $D/logs/legion-2-*.log | head -1)
echo "LOG $L" >> $OUT/head.txt
grep -am1 "conv tier: " "$L" | cut -c1-200 >> $OUT/head.txt
export LB_URL=http://127.0.0.1:$PORT PROBE_BASE=http://127.0.0.1:$PORT LB_API_KEY=$KEY
cd $D/eval
for i in 1 2 3; do
    timeout 900 python3.11 -u qualLegion.py det 2>&1 | tail -1 | sed "s/^/DET$i /" >> $OUT/det.txt
    sleep 2
done
AGG_URL=$LB_URL AGG_MODEL=qwen3.8-flash-next-test AGG_OUT=$OUT/needle.jsonl timeout 5400 env AGG_HEADROOM=1200 python3.11 needledeep2.py tqp$LABEL 65536 > $OUT/needle.txt 2>&1
timeout 3600 python3.11 tqcell.py $OUT/prime > $OUT/prime.txt 2>&1
timeout 3600 python3.11 tqpark.py 2 > $OUT/park.txt 2>&1
timeout 3600 python3.11 tqcell.py $OUT/live > $OUT/live.txt 2>&1
du -s --block-size=1M $TIER | cut -f1 > $OUT/size.txt
find $TIER -name "*.bin" -printf "%s\n" | sort | uniq -c | sort -rn | head -4 >> $OUT/size.txt
$D/legion-lane.sh 2 stop | tail -1 >> $OUT/head.txt
echo "ARM-DONE $LABEL $(date -Is)" >> $OUT/head.txt
