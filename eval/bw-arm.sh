#!/bin/bash
# bw-arm.sh <node:0|8> <cpu:0|88> <threads> <MiB/thread> <reps> <stride> [sec]
# CPU streaming DRAM reads on one node, with the per-channel Nest sample taken in parallel.
# BD = directory holding chm.py and the built bwread (default: this file's directory).
BD=${BD:-$(cd "$(dirname "$0")" && pwd)}
NODE=$1; CPU=$2; T=$3; MIB=$4; REPS=$5; STRIDE=$6; SEC=${7:-12}
( python3 "$BD/chm.py" read "$SEC" > /tmp/bwarm.$$.chm 2>&1 ) &
PID=$!
sleep 1
numactl --cpunodebind=$NODE --membind=$NODE "$BD/bwread" $T $MIB $REPS $STRIDE
wait $PID
grep -v "^CMD" /tmp/bwarm.$$.chm
rm -f /tmp/bwarm.$$.chm
