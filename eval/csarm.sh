#!/bin/bash
# env: CS_C1=1 to also run the single-stream reburst arm (slow; the
# production lane already has that number).
# csarm.sh <on|off> [win] [streams]: boot one second-C2C-link arm and run its battery.
# on  = --expert-peer-fetch --prefill-peer-stage (both bitwise-neutral by their own docs)
# off = the same shape without them
# Conversation tier and expert profile are reset per arm, so the cold storm is cold twice.
set -uo pipefail
ARM=${1:-off}
WIN=${2:-122880}
N=${3:-4}
XTRA=${4:-}
LANE=${CS_LANE:-/data/work/legion/legion-lane.sh}
# A battery never sits on the production port: the lane's own port comes from the arm env, and the
# probes below have to ask the same one, or an idle production boot answers and the arm looks green.
PORT=${CS_PORT:-8090}
E=/data/work/legion/eval
D=/data/work/legion/logs
export LEGION_LANE_ENV=/data/work/legion/lane-ab.env
[ -r "$LEGION_LANE_ENV" ] || { echo "ARM-FAIL no $LEGION_LANE_ENV"; exit 3; }
# the arm's flags: by name, or given outright ("on"/"off" stay the C2C-link pair)
PEERFLAGS=$XTRA
[ -n "$PEERFLAGS" ] || { PEERFLAGS=""; [ "$ARM" = on ] && PEERFLAGS="--expert-peer-fetch --prefill-peer-stage"; }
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
# fail fast: check the running process's own argv, which is what the arm asked for. The log
# says "prefill peer staging" where the flag reads --prefill-peer-stage, so grepping the log
# for a flag is how a wrong boot passes for an arm.
# Ask the port, not a pidfile: the lane's file lives with its logs and a battery that reuses a
# stale one reads a dead pid, gets an empty argv, and fails every arm on its own checks (2026-12-10).
P=$(pgrep -f "serve --model.*--port $PORT\b" | head -1)
[ -n "$P" ] || { echo "ARM-FAIL no process on port $PORT"; exit 4; }
CMDLINE=$(tr "\0" " " < /proc/$P/cmdline 2>/dev/null)
[ -n "$CMDLINE" ] || { echo "ARM-FAIL empty argv for pid $P"; exit 4; }
echo "ARGV $CMDLINE" | cut -c1-300
for f in $PEERFLAGS; do
    echo "$CMDLINE" | grep -q -- "$f" || { echo "ARM-FAIL flag $f not in the argv"; exit 4; }
done
# an "off" boot must not carry the link flags
[ "$ARM" != off ] || { echo "$CMDLINE" | grep -q -- "--prefill-peer-stage" \
    && { echo "ARM-FAIL peer flags in an off boot"; exit 4; }; }
echo "$CMDLINE" | grep -q "conv-tier-ab" || { echo "ARM-FAIL wrong conv tier"; exit 5; }
grep -aq "profile=Some" "$L" || { echo "ARM-FAIL profile not seeded"; exit 6; }
curl -sf -o /dev/null -H "Authorization: Bearer $(. /data/work/legion/lane.env; echo $LEGION_API_KEY)" "http://127.0.0.1:$PORT/v1/models" || { echo "ARM-FAIL key/health on $PORT"; exit 7; }

cd $E || exit 1
. /data/work/legion/lane.env
export LB_URL="http://127.0.0.1:$PORT"
export PROBE_BASE="$LB_URL"
[ "${CS_SKIP_S1:-0}" = 1 ] || echo "-- single cold prompt (the shape peer staging is for: the peer is idle) --"
[ "${CS_SKIP_S1:-0}" = 1 ] || true
CS_SEED=$((20261201+7)) timeout 1500 python3 -u coldstorm.py $WIN 1 a${ARM}s1a
CS_SEED=$((20261201+7)) timeout 1500 python3 -u coldstorm.py $WIN 1 a${ARM}s1b
# the shape --prefill-peer-stage is documented for: one prompt on one stage, its pair idle
echo "-- cold storm (all $N unseen) --"
timeout 2400 python3 -u coldstorm.py $WIN $N a${ARM}c4
echo "-- same corpora, warm --"
timeout 1800 python3 -u coldstorm.py $WIN $N a${ARM}c4w
echo "-- reburst C4 / C1 --"
[ "${CS_SKIP_RB:-0}" = 1 ] || { timeout 1800 python3 -u reburst.py $WIN 4 a${ARM}r4 > $D/a${ARM}-rb-c4.json 2>&1; echo "rb-c4 rc=$?"; tail -c 260 $D/a${ARM}-rb-c4.json; }
[ "${CS_C1:-0}" = 1 ] && { timeout 1200 python3 -u reburst.py $WIN 1 a${ARM}r1 > $D/a${ARM}-rb-c1.json 2>&1; echo "rb-c1 rc=$?"; tail -c 260 $D/a${ARM}-rb-c1.json; }
echo "-- engine accounting --"
python3 csread.py "$L" --min-prompt 100000
echo "ARM-END $ARM $(date +%H:%M:%S)"
