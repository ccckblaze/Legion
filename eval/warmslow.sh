#!/bin/bash
# warmslow.sh <tag> [extra-legion-args...] - the warm-tail step-attribution run on the 4-card shape.
# Same lane as eval/mix4.sh (port 8091, fresh conv-tier, off the production port) but it boots with
# LEGION_DEBUG_STEP_TIMING=2, so *every* prompt-bearing step logs its chunk, not the 64th
# (docs/ac922-agent-storm-floor.md: the production boot has 2 prompt-step lines against 667 decode
# ones, which is not enough to say whether a warm tail is starved or merely small).
set -uo pipefail
D=/data/work/legion
TAG=${1:?usage: warmslow.sh <tag> [extra-legion-args...]}; shift
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
ENVF=$D/wb_ws_$TAG.env
OUT=$D/warmslow; mkdir -p $OUT
{
  echo ". $D/lane.env"
  echo "export LEGION_PORT=8091"
  echo "export LEGION_DEBUG_STEP_TIMING=2"
  echo "export LEGION_EXTRA=\"\$(echo \"\$LEGION_EXTRA\" | sed 's#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk /data/cache/conv-tier-ws-$TAG#') $*\""
} > $ENVF
rm -rf /data/cache/conv-tier-ws-$TAG; mkdir -p /data/cache/conv-tier-ws-$TAG
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh 4 restart | tail -2
for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:8091/health >/dev/null 2>&1 && break; sleep 5; done
L=$(ls -t $D/logs/legion-4-*.log | head -1); echo "BOOTLOG $L" | tee -a $OUT/$TAG.log
cd $D/eval
LB_URL=http://127.0.0.1:8091 LB_API_KEY=$KEY \
WS_PROMPT=${WS_PROMPT:-150000} WS_TURNS=${WS_TURNS:-6} WS_DTOK=${WS_DTOK:-1000} \
WS_COMPETE=${WS_COMPETE:-1} timeout 3600 python3.11 warmslow.py > $OUT/$TAG.jsonl 2>&1
cat $OUT/$TAG.jsonl
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh 4 stop | tail -1
grep -ac "step timing" "$L" > $OUT/$TAG.steps
echo "WARMSLOW-DONE $TAG $(date -Is)"
