#!/bin/bash
# fw4-rerun - the full window x4 on the loop-share shape, on its own boot, on the right port
# (the 4sh/on2 fw cells failed against 127.0.0.1:8090, the production default the harness
# keeps when the caller forgets `AB_URL` - not against the lane). Fresh boot, no cells first.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OUT=f5; SUM=$OUT/summary-fw4.txt; : > "$SUM"
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
say "== boot share-shape fw x4 (port 8096)"
LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh-on.env $LANE 4 restart > "$OUT/fw4.boot" 2>&1 \
  || { say "BOOT-FAIL"; tail -20 "$OUT/fw4.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 5; }
for _ in $(seq 1 200); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8096/health)" = 200 ] && break; sleep 3; done
lg=$(ls -t logs/legion-4-*.log | head -1); say "  log=$(basename "$lg")"
AB_URL="http://127.0.0.1:8096" LB_URL="http://127.0.0.1:8096" LB_API_KEY=$KEY \
  timeout 3300 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/fw4.fw" 2>&1
say "  fw rc=$? $(grep -oE 'FULLWINDOW-PASS [0-9]+/[0-9]+|FULLWINDOW-FAIL|held_edge[^ ]*|warm [0-9] ok=[A-Za-z]+' "$OUT/fw4.fw" | head -4 | tr "\n" " ")"
grep -E "^warm|^RESULT" "$OUT/fw4.fw" | sed 's/^/   /' | tee -a "$SUM"
grep -aoE "cudaMalloc failed: out of memory" "$lg" | wc -l | sed 's/^/   OOM lines: /' | tee -a "$SUM"
$LANE 4 stop > /dev/null 2>&1
say "fw4 done"
