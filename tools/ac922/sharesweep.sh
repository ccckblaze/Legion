#!/bin/bash
# sharesweep.sh <tag> [cards] - one boot, every decode-wall-share arm, priced in the shape
# production actually runs.
#
# sharewall.sh walks its arms across boots (one boot per arm). This box drifts +-15 % boot to boot
# on an identical fixture, which is wider than the difference between the arms being separated, so
# a ladder has to live inside one boot: `LEGION_DECODE_WALL_SHARE_FILE` is re-read by the engine at
# every prompt-bearing step, and sharesweep.py writes the arm between rounds. Same tier, same cache
# state, same corpus for every arm.
#
# The 4-card lane is the production card set, so this does not boot beside the lane: stop it first
# (S70 says the warm-turn stretch is a production-shaped effect, and production is the thing being
# priced). Loopback plus a port nobody was told about, so nothing that already knows the lane can
# reach it.
#
# env: SW_BIN (binary to boot, default lane.env's), SW_PHASES (decode-row counts to price, one
#      fixture run each inside the same boot), SW_ARMS, SW_REPEATS, SW_CHARS, SW_ADD,
#      SW_FILL_TOKENS, LEGION_PORT (default 8095)
set -uo pipefail
D=/data/work/legion
TAG=${1:?usage: sharesweep.sh <tag> [cards]}
CARDS=${2:-4}
PORT=${LEGION_PORT:-8095}
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
SF=/tmp/legion-wall-share-$TAG
ENVF=$D/wb_ss_$TAG.env
OUT=$D/anchor; mkdir -p $OUT
echo 0 > $SF
{
  echo ". $D/lane.env"
  echo "export LEGION_PORT=$PORT"
  echo "export LEGION_HOST_BIND=127.0.0.1"
  echo "export LEGION_DEBUG_STEP_TIMING=2"
  echo "export LEGION_DECODE_WALL_SHARE=0"
  echo "export LEGION_DECODE_WALL_SHARE_FILE=$SF"
  # `decode wall rounds` is a debug! line, so an info-only boot never shows it; the target is
  # scoped to the module that logs it, which is how f10.sh read the same counter (f8.sh: reading
  # debug lines does not change what the engine decides).
  echo "export RUST_LOG=\"\${SW_RUST_LOG:-info,legion::engine::lm=debug}\""
  echo 'export LEGION_BIN="${SW_BIN:-$LEGION_BIN}"'
  echo "export LEGION_EXTRA=\"\$(echo \"\$LEGION_EXTRA\" | sed 's#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk /data/cache/conv-tier-ss-$TAG#')\""
} > $ENVF
rm -rf /data/cache/conv-tier-ss-$TAG; mkdir -p /data/cache/conv-tier-ss-$TAG
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh $CARDS restart | tail -2
for i in $(seq 1 240); do curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 5; done
L=$(ls -t $D/logs/legion-$CARDS-*.log | head -1); echo "BOOTLOG $L tag=$TAG" | tee -a $OUT/$TAG.log
cd $D/eval
# One boot, one phase per row count. The share's price is a property of the shape, so the ladder
# has to be walked in rows as well as in percent: S71 says two rows lose, §69.23 says eight rows in
# a cold storm gain, and the gate that goes into lane.env is the crossing point between them.
rc=0
for F in ${SW_PHASES:-4}; do
  echo "### phase rows=$F $(date -Is)"
  LB_URL=http://127.0.0.1:$PORT LB_API_KEY=$KEY SW_SHARE_FILE=$SF SW_FILLERS=$F \
    timeout 5400 python3.11 sharesweep.py > $OUT/ss_${TAG}_r$F.jsonl 2>&1 || rc=$?
  tail -6 $OUT/ss_${TAG}_r$F.jsonl
done
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh $CARDS stop | tail -1
grep -aE "request done|decode wall rounds" "$L" > $OUT/ss_$TAG.engine
echo "SHARESWEEP-DONE $TAG rc=$rc $(date -Is)"
