#!/bin/bash
# off-rerun - the taxed 4-stage shape (LEGION_LOOP_SHARE=false) with the speed cells too, so the
# 4sh table can say what loop SHARE costs apart from what the loop costs: off-cells vs on-cells
# is the share arm's speed line, on-cells vs the q4arms NVFP4 no-loop row is the loop tax.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OUT=f5; SUM=$OUT/summary-off2.txt; : > "$SUM"
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
say "== boot share-off cells (port 8196, bin-share2.new)"
LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh-off.env $LANE 4 restart > "$OUT/off2.boot" 2>&1 \
  || { say "BOOT-FAIL"; tail -20 "$OUT/off2.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 5; }
for _ in $(seq 1 200); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8196/health)" = 200 ] && break; sleep 3; done
lg=$(ls -t logs/legion-4-*.log | head -1); say "  log=$(basename "$lg")"
grep -aE "expert cache layers" "$lg" | tail -1 | cut -c1-150 | sed 's/^/   /' | tee -a "$SUM"
AGG_URL="http://127.0.0.1:8196" AGG_MODEL=qwen3.8-flash-next-test LB_API_KEY=$KEY \
  AGG_OUT=/data/work/legion/aggarm-4sh.jsonl \
  timeout 3000 python3 eval/aggarm.py "4sh-off2" 123000 300 2>&1 | grep -E "^4sh-off2|agg" | tail -4 | sed 's/^/   /' | tee -a "$SUM"
AB_URL="http://127.0.0.1:8196" LB_URL="http://127.0.0.1:8196" timeout 3000 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/off2.fw" 2>&1
say "  fw rc=$? $(grep -oE 'FULLWINDOW-PASS [0-9]+/[0-9]+|FAIL[^ ]*|warm [0-9] ok=[A-Za-z]+' "$OUT/off2.fw" | head -3 | tr "\n" " ")"
$LANE 4 stop > /dev/null 2>&1
say "off2 done"
