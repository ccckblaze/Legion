#!/bin/bash
# q4meas - the q4 arm measurement chain against an already-running boot (:8097).
# det x3, then the decode ladder, then 2x262K full window. Results in f5/q4meas.*.
set -uo pipefail
exec 9>/tmp/q4meas.lock; flock -n 9 || { echo "q4meas already running"; exit 9; }
cd /data/work/legion || exit 2
OUT=f5; PORT=${Q4_PORT:-8097}
source lane.env >/dev/null 2>&1
export LB_URL="http://127.0.0.1:$PORT"
export AGG_URL="$LB_URL" RT_LADDER=cross DETPORT=$PORT
export LB_MODEL=${LB_MODEL:-qwen3.8-flash-next-test}
export AGG_MODEL="$LB_MODEL"
export LB_API_KEY=${LEGION_API_KEY:-${LB_API_KEY:-}}
SUM=$OUT/q4meas.summary.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
say "q4meas start port=$PORT bin=$(sha256sum /data/work/legion/bin-q4.new | cut -c1-8)"
timeout 900 python3.11 det3.py > "$OUT/q4meas.det" 2>&1; say "det3 rc=$?"
grep -E "^(det|DET|sha|SUMMARY|FAIL|OK)" "$OUT/q4meas.det" | tail -8 | sed "s/^/   /" | tee -a "$SUM"
timeout 2400 python3.11 eval/r5ktg.py > "$OUT/q4meas.lad" 2>&1; say "ladder rc=$?"
grep -E "^(s2k_x1|s8k|c8k|c20k|c33k|c64k|LADDER|AGG|tg|pp)" "$OUT/q4meas.lad" | tail -14 | sed "s/^/   /" | tee -a "$SUM"
timeout 2400 python3.11 eval/fullwindow.py run --n 2 --gen 512 --total 262144 > "$OUT/q4meas.fw" 2>&1; say "fullwindow rc=$?"
grep -E "^warm|^RESULT|^FULLWINDOW" "$OUT/q4meas.fw" | sed "s/^/   /" | tee -a "$SUM"
lg=$(ls -t logs/legion-4-*.log | head -1)
say "log=$(basename $lg) warn=$(grep -acE " WARN | ERROR " $lg) geom=$(grep -ac GEOMETRY-PASS $lg)"
grep -aoE "hit_rate=[0-9.]+" "$lg" | sort -u | tail -3 | tr "\n" " " | sed "s/^/   /" | tee -a "$SUM"; echo | tee -a "$SUM"
say "q4meas done"
