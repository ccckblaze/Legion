#!/bin/bash
# bw-pair.sh <cpu> <memnode> <gpuA> <gpuB> [sec]
# Two cards pulling pinned host memory at once; reports per-card GB/s plus the channel shares.
# The 96 MiB buffer is deliberate: production leaves ~0.6-1.6 GiB free per card.
BD=${BD:-$(cd "$(dirname "$0")" && pwd)}
CP=$1; MN=$2; GA=$3; GB=$4; SEC=${5:-8}
python3 "$BD/chm.py" read "$SEC" > /tmp/bwpair.$$.txt 2>&1 &
PS=$!
sleep 1
numactl --physcpubind=$CP --membind=$MN "$BD/c2cbench" $GA $((SEC-2)) 96 > /tmp/bwpair.$$.a &
numactl --physcpubind=$((CP+2)) --membind=$MN "$BD/c2cbench" $GB $((SEC-2)) 96 > /tmp/bwpair.$$.b &
wait $(jobs -p | grep -v $PS) 2>/dev/null
cat /tmp/bwpair.$$.a /tmp/bwpair.$$.b; grep -v "^CMD" /tmp/bwpair.$$.txt
wait $PS 2>/dev/null; rm -f /tmp/bwpair.$$.{a,b,txt}
