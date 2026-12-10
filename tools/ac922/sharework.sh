#!/bin/bash
# sharework.sh <tag> [cards] - one boot, every decode-wall-share arm, priced on finished work.

# The pair to sharework.py, in the same shape the production lane boots in: loopback, a port nobody
# was told about, lane.env's flags, and its own conv-tier so the arms do not touch the production
# cache. Stop the lane first - the 4-card set is the production card set.
#
# env: SW_BIN, SW_ARMS, SW_REPS, SW_FILLERS, SW_FILL_TOKENS, SW_CHARS, SW_ADD, LEGION_PORT (8096)
set -uo pipefail
D=/data/work/legion
TAG=${1:?usage: sharework.sh <tag> [cards]}
CARDS=${2:-4}
PORT=${LEGION_PORT:-8096}
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
SF=/tmp/legion-wall-share-$TAG
ENVF=$D/wb_sw_$TAG.env
OUT=$D/anchor; mkdir -p $OUT
echo 0 > $SF
{
  echo ". $D/lane.env"
  echo "export LEGION_PORT=$PORT"
  echo "export LEGION_HOST_BIND=127.0.0.1"
  echo "export LEGION_DEBUG_STEP_TIMING=2"
  echo "export LEGION_DECODE_WALL_SHARE=0"
  echo "export LEGION_DECODE_WALL_SHARE_FILE=$SF"
  echo 'export LEGION_BIN="${SW_BIN:-$LEGION_BIN}"'
  echo "export RUST_LOG=\"\${SW_RUST_LOG:-info,legion::engine::lm=debug}\""
  echo "export LEGION_EXTRA=\"\$(echo \"\$LEGION_EXTRA\" | sed 's#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk /data/cache/conv-tier-$TAG#')\""
} > $ENVF
rm -rf /data/cache/conv-tier-$TAG; mkdir -p /data/cache/conv-tier-$TAG
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh $CARDS restart | tail -2
for i in $(seq 1 240); do curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 5; done
L=$(ls -t $D/logs/legion-$CARDS-*.log | head -1); echo "BOOTLOG $L tag=$TAG" | tee -a $OUT/$TAG.log
LB_URL=http://127.0.0.1:$PORT LB_API_KEY=$KEY SW_SHARE_FILE=$SF timeout 2400 python3.11 $D/eval/sharework.py \
  > $OUT/sw_$TAG.jsonl 2>&1
rc=$?
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh $CARDS stop | tail -1
grep -aE "request done|decode wall rounds|decode step timing" "$L" > $OUT/sw_$TAG.engine
echo "SHAREWORK-DONE $TAG rc=$rc $(date -Is)"
