#!/bin/bash
# bw-share.sh <node> <threads> <GiB/thread> <seconds>
# Saturate a node's DRAM read path and report the per-channel share, i.e. whether the
# hardware interleave actually fans one requester across all populated channels.
BD=${BD:-$(cd "$(dirname "$0")" && pwd)}
N=$1; T=$2; G=$3; SEC=$4
python3 "$BD/chm.py" read "$SEC" > /tmp/bwshare.$$.txt 2>&1 &
PS=$!
sleep 1
( timeout "$SEC" bash -c "while :; do numactl --cpunodebind=$N --membind=$N '$BD/bwread' $T $((G*1024)) 3 >/dev/null; done" ) &
PW=$!
wait $PS 2>/dev/null; kill $PW 2>/dev/null; wait 2>/dev/null
grep -v "^CMD" /tmp/bwshare.$$.txt
rm -f /tmp/bwshare.$$.txt
