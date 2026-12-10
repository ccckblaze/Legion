#!/bin/bash
# mixstep.sh <tag> <extra...> - storm-floor step-granularity arms (docs/ac922-agent-storm-floor.md).
#
# Question: the warm agent turn's 15.5 s first-token floor is the cold deep row's 8192-token
# prefill chunk (7.7 s/step), not a state replay.  Does halving the chunk buy the warm floor
# back, and what does the cold row's own wall pay?  dev lane (2 cards, 8097), fresh conv-disk,
# stormturn shape (1 deep cold + follow-ups + RT_STORM concurrent colds).
#
# Each arm: boot, stormturn, teardown.  Compare <tag>.p1 lines "B quiet / C storm / D drained"
# queue_ms+wall across arms.  Changing batch shape => the three quality gates before adopting.
set -uo pipefail
D=/data/work/legion
TAG=${1:?usage: mixstep.sh <tag> [extra-legion-args...]}; shift
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
OUT=$D/mixstep; mkdir -p $OUT
rm -rf /data/cache/conv-tier-mix-$TAG; mkdir -p /data/cache/conv-tier-mix-$TAG
LEGION_ARM="" LEGION_LANE_ENV=$D/wb_mix_$TAG.env LEGION_EXTRA="--conv-disk /data/cache/conv-tier-mix-$TAG --conv-disk-gib 64 --conv-disk-ttl-min 0 --undeclared-tool-calls call --default-max-tokens 4096 $*" \
  $D/legion-lane.sh 2 restart | tail -1
for i in $(seq 1 120); do curl -s -m 2 http://127.0.0.1:8097/health >/dev/null 2>&1 && break; sleep 5; done
cd $D/eval
LB_URL=http://127.0.0.1:8097 PROBE_BASE=http://127.0.0.1:8097 LB_API_KEY=$KEY \
RT_TURNS=800000 RT_STORM=2 timeout 2400 python3.11 stormturn.py > $OUT/$TAG.p1 2>&1
tail -14 $OUT/$TAG.p1
$D/legion-lane.sh 2 stop | tail -1
echo "MIXSTEP-DONE $TAG"
