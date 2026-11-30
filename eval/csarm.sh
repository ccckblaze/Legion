#!/bin/bash
# csarm.sh <on|off> [win] [streams]: boot one second-C2C-link arm and run its battery.
# on  = --expert-peer-fetch --prefill-peer-stage (both bitwise-neutral by their own docs)
# off = the same shape without them
# Conversation tier and expert profile are reset per arm, so the cold storm is cold twice.
set -uo pipefail
ARM=${1:-off}
WIN=${2:-122880}
N=${3:-4}
LANE=/data/work/legion-src-ct/scripts/legion-lane.sh
E=/data/work/legion/eval
D=/data/work/legion/logs
export LEGION_LANE_ENV=/data/work/legion/lane-ab.env
[ -r "$LEGION_LANE_ENV" ] || { echo "ARM-FAIL no $LEGION_LANE_ENV"; exit 3; }
PEERFLAGS=""
[ "$ARM" = on ] && PEERFLAGS="--expert-peer-fetch --prefill-peer-stage"
export PEERFLAGS

echo "ARM-START $ARM peer=[$PEERFLAGS] $(date +%H:%M:%S)"
bash $LANE 4 stop >/dev/null 2>&1
rm -rf /data/cache/conv-tier-ab
mkdir -p /data/cache/conv-tier-ab
sleep 6
# the engine must be down before the profile file is replaced (it merges on TERM). The keep
# snapshot is made once, before the first arm, so both arms seed from the same profile.
[ -r /data/work/expert-profile-ab.keep ] || cp -a /data/work/expert-profile-legion.bin \
    /data/work/expert-profile-ab.keep
cp -a /data/work/expert-profile-ab.keep /data/work/expert-profile-ab.bin
bash $LANE 4 start
L=$(ls -t $D/legion-4-*.log | head -1)
echo "LOG $(basename "$L")"
grep -aE "prefill peer staging|expert peer fetch" "$L" | sed -e 's/^.*INFO //' | cut -c1-70
grep -aE "GEOMETRY-PASS|listening on" "$L" | tail -2
# fail fast: the boot must be the arm, with its own conv tier, profile seed and API key
grep -aq "prefill peer staging" "$L" && GOT=peer || GOT=plain
[ "$ARM" = on ] && WANT=peer || WANT=plain
[ "$GOT" = "$WANT" ] || { echo "ARM-FAIL boot=$GOT want=$WANT"; exit 4; }
grep -aq "conv-tier-ab" "$L" || { echo "ARM-FAIL wrong conv tier"; exit 5; }
grep -aq "profile=Some" "$L" || { echo "ARM-FAIL profile not seeded"; exit 6; }
curl -sf -o /dev/null -H "Authorization: Bearer $(. /data/work/legion/lane.env; echo $LEGION_API_KEY)" http://127.0.0.1:8090/v1/models || { echo "ARM-FAIL key/health"; exit 7; }

cd $E || exit 1
. /data/work/legion/lane.env
export LB_URL="http://127.0.0.1:${LEGION_PORT:-8090}"
export PROBE_BASE="$LB_URL"
echo "-- cold storm (all $N unseen) --"
timeout 2400 python3 -u coldstorm.py $WIN $N a${ARM}c4
echo "-- same corpora, warm --"
timeout 1800 python3 -u coldstorm.py $WIN $N a${ARM}c4w
echo "-- reburst C4 / C1 --"
timeout 1800 python3 -u reburst.py $WIN 4 a${ARM}r4 > $D/a${ARM}-rb-c4.json 2>&1; echo "rb-c4 rc=$?"; tail -c 260 $D/a${ARM}-rb-c4.json
timeout 1200 python3 -u reburst.py $WIN 1 a${ARM}r1 > $D/a${ARM}-rb-c1.json 2>&1; echo "rb-c1 rc=$?"; tail -c 260 $D/a${ARM}-rb-c1.json
echo "-- engine accounting --"
python3 csread.py "$L" --min-prompt 100000
echo "ARM-END $ARM $(date +%H:%M:%S)"
