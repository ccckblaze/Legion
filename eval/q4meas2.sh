#!/bin/bash
# q4meas2 - the rest of the q4 gate set on a running arm: det x3, then the full ladder
# (the multi-row window: s8k_x4 and m33k_x2), which RT_LADDER=cross skips.
set -u
cd /data/work/legion || exit 2
OUT=f5; PORT=${Q4_PORT:-8097}
source lane.env >/dev/null 2>&1
export LB_URL="http://127.0.0.1:$PORT"
export AGG_URL="$LB_URL" DETPORT=$PORT RT_LADDER=full
export LB_MODEL=${LB_MODEL:-qwen3.8-flash-next-test}
export AGG_MODEL="$LB_MODEL"
export LB_API_KEY=${LEGION_API_KEY:-${LB_API_KEY:-}}
SUM=$OUT/q4meas2.summary.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
say "q4meas2 start port=$PORT"
timeout 900 python3.11 det3r.py > "$OUT/q4meas2.det" 2>&1; say "det3 rc=$?"
tail -10 "$OUT/q4meas2.det" | sed "s/^/   /" | tee -a "$SUM"
timeout 1800 python3.11 r5ktg.py > "$OUT/q4meas2.lad" 2>&1; say "ladder-full rc=$?"
cat "$OUT/q4meas2.lad" | sed "s/^/   /" | tee -a "$SUM"
lg=$(ls -t logs/legion-4-*.log | head -1)
say "log=$(basename $lg) warn=$(grep -acE " WARN | ERROR " $lg) hit=$(grep -aoc "hit_rate=1.0" $lg)"
say "q4meas2 done"
