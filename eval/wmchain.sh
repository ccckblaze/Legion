#!/bin/bash
# wmchain.sh - the two discriminators left void by SS60.21, back to back on one lane.
#
# Why a chain instead of two launches: pass 5 and pass 6 both died because a second harness called
# legion-lane.sh 4 restart while the first was still measuring, and the first's error-path teardown
# then stopped the second's engine (docs/ac922-nvfp4-loop-ops.md SS60.21). The lane lock (f5556bd)
# makes that impossible now, but a lock that aborts the second pass only protects the first one's
# data; a chain keeps both, and it restores production between them rather than only at the end.
#
# Order, and what each one decides:
#  1. depths - four rounds in ONE boot at two window depths (8 192 then 65 536), each depth paired
#     0/90 inside the same boot. If a decode round's cost is the row's own KV read, shallow rows must
#     multiply in-grant and deep ones must not; that splits "per-row KV" from "per-row weights"
#     without any boot drift, because the whole comparison lives in one process.
#  2. source - the same 4 x 65 536 shape with one shared corpus (WM_SAME=1), i.e. four rows that route
#     to the same experts at every step. It is the upper bound on in-round sharing: if the union of
#     routed experts is what a round pays for, this is where it shows.
#
# WM_FORCE=1 is required: after a handback the new boot emits three calibration probes of its own, so
# the r5 quiet guard reads non-zero for five minutes whatever the users do (SS60.21). Quiet is checked
# by hand before this chain starts; each pass still writes its own bill under f5/.
cd /data/work/legion || exit 2
common="WM_FORCE=1 WM_CAP_MS=900 WM_ARMS=0,90,0,90 WM_BOX=900 WM_DRAIN=600 WM_N_DEC=4 WM_N_COLD=2 WM_COLD_WIN=131072 WM_TIMEOUT=1800"
say() { echo "$(date +%H:%M:%S) CHAIN $*"; }

say "pass depths start (8192,8192,65536,65536 x 4 rows, same=0)"
env WM_SAME=0 WM_TAG=wmdep WM_DEC_WIN=8192,8192,65536,65536 WM_OUTDIR=f5/wallmixdep $common bash eval/wallmix3.sh
say "pass depths rc=$? -> $(grep -c '^round' f5/wallmixdep/bill.txt 2>/dev/null) rounds"
sleep 45

say "pass source start (65536 x 4 rows, same=1)"
env WM_SAME=1 WM_TAG=wmsrc WM_DEC_WIN=65536 WM_OUTDIR=f5/wallmixsrc $common bash eval/wallmix3.sh
say "pass source rc=$? -> $(grep -c '^round' f5/wallmixsrc/bill.txt 2>/dev/null) rounds"
say CHAIN DONE
