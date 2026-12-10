#!/bin/bash
# tqxboot.sh <label R|T> <codec off|v-tq4> - cross-boot revive check for one tier-TQ arm.
# Restarts the dev lane on the arm's EXISTING tier dir (fresh process, warm disk),
# posts the tqcell ladder again and compares the answer hashes against the same
# arm's in-boot cells (tqgate/<label>/live/cell-*.json): a disk round-trip across a
# boot must not move the greedy path. Also records on-disk size vs the other arm.
#
# ROUND (env, default 1): the reference cells are tqgate/<label>/live/cell-*.json for round 1,
# and tqgate/<label>/xboot/cell-*.json for round >=2 - so an arm whose in-boot ladder was cut
# short (AC922 2026-12-10: the T arm's `live` stage died when the lane was stopped for its own
# xboot) still gets a real cross-boot check, from two independent revive waves off the disk.
# Output lands in tqgate/<label>/xboot for round 1 and tqgate/<label>/xboot<ROUND> after it.
set -uo pipefail
LABEL=$1
CODEC=$2
D=/data/work/legion
ROUND=${ROUND:-1}
OUT=$D/tqgate/$LABEL/xboot$([ "$ROUND" = 1 ] || echo "$ROUND")
REF=$D/tqgate/$LABEL/$([ "$ROUND" = 1 ] && echo live || echo xboot)
mkdir -p "$OUT"
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
echo "== xboot $LABEL round=$ROUND ref=$REF codec=$CODEC $(date -Is)" > $OUT/head.txt
ls -1 /data/cache/conv-tier-tqg-$LABEL >> $OUT/head.txt
$D/legion-lane.sh 2 stop | tail -1 >> $OUT/head.txt
LEGION_ARM="--conv-disk-codec $CODEC" LEGION_LANE_ENV=$D/wb_tqg_$LABEL.env $D/legion-lane.sh 2 restart | tail -1 >> $OUT/head.txt
for i in $(seq 1 120); do
    curl -s -m 2 http://127.0.0.1:8097/health > /dev/null 2>&1 && break
    sleep 5
done
L=$(ls -t $D/logs/legion-2-*.log | head -1)
echo "LOG $L" >> $OUT/head.txt
grep -am1 "conv tier: live" "$L" >> $OUT/head.txt
export LB_URL=http://127.0.0.1:8097 PROBE_BASE=http://127.0.0.1:8097 LB_API_KEY=$KEY
cd $D/eval
timeout 3600 python3 tqcell.py $OUT > $OUT/cells.txt 2>&1
curl -s -m 5 http://127.0.0.1:8097/health | python3 -c "import json,sys; c=json.load(sys.stdin)[\"conv_tier\"]; print(\"HEALTH hydrated=%s walks=%s chains=%s blobs_ok=%s states_ok=%s\" % (c[\"tokens_hydrated\"], c[\"walks\"], c[\"chains_present\"], c[\"blobs_ok\"], c[\"states_ok\"]))" >> $OUT/cells.txt
grep -a hydrated "$L" | tail -8 | cut -c1-150 >> $OUT/cells.txt
du -s --block-size=1M /data/cache/conv-tier-tqg-$LABEL >> $OUT/cells.txt
XOUT=$OUT XLABEL=$LABEL REF=$REF python3 - <<'PY' >> $OUT/cells.txt
import json, glob, os
ref_dir = os.environ.get("REF", "/data/work/legion/tqgate/%s/live" % os.environ["XLABEL"])
for f in sorted(glob.glob(os.path.join(os.environ.get("XOUT","."),"cell-*.json"))):
    L=int(os.path.basename(f)[5:-11])
    ref=os.path.join(ref_dir, "cell-%d.json" % L)
    try: a=json.load(open(f))["h"]; b=json.load(open(ref))["h"]
    except Exception as e: print("L%d ERR %s" % (L,e)); continue
    print("L%d %s" % (L, "MATCH" if a==b else "DIVERGE "+a+" vs "+b))
PY
$D/legion-lane.sh 2 stop | tail -1 >> $OUT/head.txt
echo "XBOOT-DONE $LABEL $(date -Is)" >> $OUT/head.txt
