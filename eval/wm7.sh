#!/bin/bash
# wm7.sh - the pure-decode control: a window of N rows and no prompt rows at all.
#
# Everything measured so far prices decode rounds that are interleaved with cold prefill, and every
# such round came back at ~25 tok/s: 27.2 at four shallow rows, 22.6/22.8 at four deep rows,
# 27.0 at two deep rows, 27.2 with one shared corpus. Depth, rows and routing overlap do not move it,
# so the question left is whether ~25 tok/s is what this engine's decode path costs per token at all
# (in which case no scheduling change can multiply an aggregate, and only another engine instance
# can), or whether it is an artefact of the mixed shape.
#
# With WM_N_COLD=0 there is nothing for the box to wait for, so a round is a fixed timed window of
# N decoding rows - the same measurement as the single-stream ruler that reads ~30 tok/s deep, run at
# four rows. Two boots: N_DEC=4 then N_DEC=1, so the ratio is the batching dividend, with the +-15 %
# boot drift visible in the two rounds inside each boot.
#
# env: W7_ROWS (default "4 1") W7_BOX (default 200)
cd /data/work/legion || exit 2
for rows in ${W7_ROWS:-"4 1"}; do
  out=f5/wallmix7-$rows
  mkdir -p "$out"
  echo "$(date +%H:%M:%S) W7 boot rows=$rows box=${W7_BOX:-200} -> $out"
  env WM_FORCE=1 WM_SAME=0 WM_TAG=w7r$rows WM_OUTDIR=$out WM_CAP_MS=900 WM_ARMS=0,0 \
      WM_BOX=${W7_BOX:-200} WM_DRAIN=600 WM_N_DEC=$rows WM_DEC_WIN=65536 WM_N_COLD=0 \
      WM_TIMEOUT=1200 bash eval/wallmix3.sh
  echo "$(date +%H:%M:%S) W7 rows=$rows rc=$? -> $(grep -c '^round' $out/bill.txt 2>/dev/null) rounds"
  sleep 30
done
echo "$(date +%H:%M:%S) W7 DONE"
