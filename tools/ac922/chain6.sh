#!/bin/bash
# chain6.sh <arm-tag> [passes] [mid-passes] - the deep-band concurrency curve on ONE boot, replayed
# from disk (#60.10n), optionally preceded by the mid band (#60.10p).
#
# `aggbench.py` strips the `-kN` tail into ARM, so `b3deep-c4-1-k1..k2` are the very texts the
# conv-tier already holds: a fresh boot REVIVES them (cold=0) instead of paying a ~250 s cold 260K
# prefill, which is what makes two boots comparable at all.
#
# The leading pass is a warmer, not a measurement.  Right after a boot the revive path still pays
# the conv-tier read and the expert-refill ramp (hit_rate climbs 0.611 -> 0.942 over 15-20 s,
# #60.9), and a tg taken inside that ramp measures the ramp, not the gate.
#
# The mid band needs its own pass count: #60.10p shows 65K C4 is bistable (109.1 vs 75.5 on the same
# boot and the same texts, -31%), because a revive whose chain is cut by KV-pool `room` drags a
# multi-second mixed prefill+decode step into the band.  One pass therefore proves nothing there -
# pass 3 with `MIDP=3` is the shortest defensible reading, and the passes must be read together with
# `rowcost.py`'s `kv_host_gb` (0.0000 = resident, >0 = streaming) or the swing looks like noise.
cd /data/work/legion || exit 1
TAG=${1:-arm}; NP=${2:-2}
MIDP=${3:-0}
P=$(cat logs/lane-6.pid 2>/dev/null); [ -n "$P" ] && kill -0 "$P" 2>/dev/null || P=$(pgrep -x bin-tick1212 | head -1)
[ -n "$P" ] || { echo "CHAIN6-NOLANE"; exit 1; }
export LB_API_KEY=$(tr "\0" "\n" < /proc/$P/environ 2>/dev/null | sed -n "s/^LB_API_KEY=//p" | head -1)
[ ${#LB_API_KEY} -gt 10 ] || { echo "CHAIN6-NOKEY"; exit 1; }
L=$(ls -t logs/legion-6-*.log | head -1)
PORT=${LB_PORT:-8090}
echo "[chain6:$TAG] start=$(date -u +%FT%TZ) log=$(basename "$L") passes=$NP"
if [ "$MIDP" -gt 0 ]; then
    for k in $(seq 1 "$MIDP"); do
        echo "[mid65-c4-k$k] $(date -u +%T)"
        timeout 900 python3.11 tools/ac922/aggbench.py "mid65k-c4-k$k" 4 65536 1024 "$PORT" "$L" 2>&1 | cut -c1-420
        sleep 10
    done
fi
echo "[warm] $(date -u +%T)"
timeout 1800 python3.11 tools/ac922/aggbench.py "b3deep-c4-1-k1" 4 260076 2048 "$PORT" "$L" >/dev/null 2>&1
for k in $(seq 1 "$NP"); do
    for C in 2 3 4; do
        echo "[deep-c$C-k$k] $(date -u +%T)"
        timeout 1800 python3.11 tools/ac922/aggbench.py "b3deep-c4-1-k$k" "$C" 260076 2048 "$PORT" "$L" 2>&1 | cut -c1-420
        sleep 15
    done
done
echo "CHAIN6-DONE"
