#!/bin/bash
# mix4.sh <tag> [extra-args] - storm-floor arms on the 4-card shape, OFF the production port.
# (docs/ac922-agent-storm-floor.md: the warm turn's 15.5 s floor = the cold row's 8192-token
# prefill chunk cadence; does halving the chunk buy it back, and at what cold-wall price?)
#
# Boots lane 4 with lane.env's promoted shape on port 8091 with a FRESH conv-disk per arm,
# runs eval/stormturn.py (1 deep cold conversation + follow-ups + RT_STORM concurrent colds),
# tears down.  The user's traffic lives on 8090; a 8090 DOWN for the length of an arm is the
# agreed window.  Restore with: ./legion-lane.sh 4 restart   (plain, no lane env override).
set -uo pipefail
D=/data/work/legion
TAG=${1:?usage: mix4.sh <tag> [extra-legion-args...]}; shift
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
ENVF=$D/wb_mix4_$TAG.env
OUT=$D/mix4; mkdir -p $OUT
{
  echo ". $D/lane.env"
  echo "export LEGION_PORT=8091"
  echo "export LEGION_EXTRA=\"\$(echo \"\$LEGION_EXTRA\" | sed 's#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk /data/cache/conv-tier-mix4-$TAG#') $*\""
} > $ENVF
rm -rf /data/cache/conv-tier-mix4-$TAG; mkdir -p /data/cache/conv-tier-mix4-$TAG
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh 4 restart | tail -2
for i in $(seq 1 200); do curl -s -m 2 http://127.0.0.1:8091/health >/dev/null 2>&1 && break; sleep 5; done
L=$(ls -t $D/logs/legion-4-*.log | head -1)
grep -am1 "conv tier: live" "$L" | cut -c1-160
cd $D/eval
LB_URL=http://127.0.0.1:8091 PROBE_BASE=http://127.0.0.1:8091 LB_API_KEY=$KEY \
RT_TURNS=${RT_TURNS:-700000} RT_STORM=${RT_STORM:-2} timeout 3600 python3.11 stormturn.py > $OUT/$TAG.p1 2>&1
grep -aE "^A|^B|^C|^D|SUM|queue" $OUT/$TAG.p1 | tail -12
LEGION_LANE_ENV=$ENVF $D/legion-lane.sh 4 stop | tail -1
echo "MIX4-DONE $TAG $(date -Is)"
