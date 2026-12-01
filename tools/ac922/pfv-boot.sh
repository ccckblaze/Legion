#!/bin/bash
# Boot one prefill-visibility arm on a lane without port leftovers.
#
# legion-lane.sh reports HEALTH-OK by probing the lane port, which a previous arm's
# process still holds while it shuts down: the check passes against the dying process
# and the real boot then fails to bind. So: stop, wait for the port to be released,
# start, and let the caller gate on the log's `listening` line before sending traffic.
#
# usage: pfv-boot.sh <BIN> <TIER-DIR> [extra arm flags]
BIN=$1; shift
TIER=$1; shift
LANE=${LANE_SH:-/data/work/legion/legion-lane.sh}
ENVF=${LEGION_LANE_ENV:-/data/work/legion/lane-pfv.env}
PORT=$(grep -o "LEGION_PORT=[0-9]*" "$ENVF" | cut -d= -f2)
"$LANE" 2 stop >/dev/null 2>&1
for p in $(pgrep -f "serve.*--port $PORT"); do kill "$p" 2>/dev/null; done
for i in $(seq 1 30); do ss -ltn | grep -q ":$PORT" || break; sleep 2; done
ss -ltn | grep -q ":$PORT" && { echo "PORT-BUSY"; exit 3; }
mkdir -p "$TIER"
RQ_BIN=$BIN LEGION_LANE_ENV=$ENVF LEGION_ARM="--conv-disk $TIER $*" "$LANE" 2 start
