#!/bin/bash
# rowcurve.sh <tag> [cards] - the aggregate-vs-rows curve in one boot, with the wall gate swept.
#
# S76 measured 1/2/4/6 rows on a boot whose LEGION_DECODE_WALL_MIN_ROWS=8, so every one of those
# points sat below the gate: a pure shape curve, but a curve that cannot be extended to 8/12 rows
# without the budget entering the reading. min_rows is a OnceLock (one value per boot) while share is
# re-read from its file every step (lm.rs:11464), so one boot can serve both arms: sweep with share=0
# (gate never pays), then write the share and repeat the >=8-row points on the same cached corpus.
#
# Loopback, a port nobody was told about, its own conv-tier: the lane must never be reachable while
# production traffic exists. Stop the lane first - the 4-card set is the production card set.
#
# env: RC_BIN, RC_ROWS ("1 2 4 6 8 12"), RC_LATE_ROWS ("8 12"), RC_SHARE_LATE (90), RC_MIN_ROWS (8),
#      RC_SHARE_FIRST (0) - the share pass 1 runs at, RC_CAP_MS (unset) - the per-row ceiling,
#      RC_TOKENS/RC_CHARS/RC_TURN/RC_SALT (see rowcurve.py), LEGION_PORT (8095)
set -uo pipefail
D=/data/work/legion
TAG=${1:?usage: rowcurve.sh <tag> [cards]}
CARDS=${2:-4}
PORT=${LEGION_PORT:-8095}
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
SF=/tmp/legion-wall-share-$TAG
ENVF=$D/wb_rc_$TAG.env
OUT=$D/anchor
mkdir -p $OUT /data/cache/conv-tier-$TAG
echo 0 > $SF
{
  echo ". $D/lane.env"
  echo "export LEGION_PORT=$PORT"
  echo "export LEGION_HOST_BIND=127.0.0.1"
  echo "export LEGION_DEBUG_STEP_TIMING=2"
  echo "export LEGION_DECODE_WALL_SHARE=0"
  echo "export LEGION_DECODE_WALL_SHARE_FILE=$SF"
  echo "export LEGION_DECODE_WALL_MIN_ROWS=${RC_MIN_ROWS:-8}"
  if [ -n "${RC_CAP_MS:-}" ]; then echo "export LEGION_DECODE_WALL_CAP_MS=$RC_CAP_MS"; fi
  echo 'export LEGION_BIN="${RC_BIN:-$LEGION_BIN}"'
  echo "export RUST_LOG=\"\${RC_RUST_LOG:-info,legion::engine::lm=debug}\""
  echo "export LEGION_EXTRA=\"\$(echo \"\$LEGION_EXTRA\" | sed 's#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk /data/cache/conv-tier-$TAG#')\""
} > $ENVF
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh $CARDS restart | tail -2
for i in $(seq 1 240); do curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break; sleep 5; done
L=$(ls -t $D/logs/legion-$CARDS-*.log | head -1)
echo "BOOTLOG $L tag=$TAG port=$PORT salt=${RC_SALT:-$TAG} rows=${RC_ROWS:-'1 2 4 6 8 12'}" | tee -a $OUT/rc_$TAG.log
export LB_URL=http://127.0.0.1:$PORT LB_API_KEY=$KEY RC_SALT=${RC_SALT:-$TAG}
echo ${RC_SHARE_FIRST:-0} > $SF
timeout 3000 python3.11 $D/eval/rowcurve.py > $OUT/rc_${TAG}_gate0.jsonl 2>&1
echo "PASS1 rc=$? share=$(cat $SF) $(date -Is)" | tee -a $OUT/rc_$TAG.log
if [ -n "${RC_LATE_ROWS:-}" ]; then
  echo ${RC_SHARE_LATE:-90} > $SF
  RC_ROWS="$RC_LATE_ROWS" timeout 2400 python3.11 $D/eval/rowcurve.py > $OUT/rc_${TAG}_gate90.jsonl 2>&1
  echo "GATE90 rc=$? share=$(cat $SF)" | tee -a $OUT/rc_$TAG.log
  echo 0 > $SF
fi
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh $CARDS stop | tail -1
grep -aE "request done|decode wall rounds" "$L" > $OUT/rc_${TAG}.engine
echo "ROWCURVE-DONE $TAG $(date -Is)" | tee -a $OUT/rc_$TAG.log
