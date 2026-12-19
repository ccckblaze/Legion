#!/bin/bash
# on2-rerun - the loop-share arm on the FIXED binary (bin-share2.new, docs 28.7): the full
# window first (the old binary's fw died in `cudaMalloc` right after the C4 cells emptied
# their windows - a fresh boot says whether that was residue or the shape), then the speed
# cells (multi-stream windows now ride the pipelined round's loop channels), then det, whose
# digests must equal the 4sh arm's (the fix moves a hand-off, no arithmetic).
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OUT=f5; SUM=$OUT/summary-on2.txt; : > "$SUM"
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
say "== boot share2 on-shape (port 8096)"
LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh-on.env $LANE 4 restart > "$OUT/on2.boot" 2>&1 \
  || { say "BOOT-FAIL"; tail -20 "$OUT/on2.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 5; }
for _ in $(seq 1 200); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8096/health)" = 200 ] && break; sleep 3; done
lg=$(ls -t logs/legion-4-*.log | head -1); say "  log=$(basename "$lg")"
grep -aE "loop share:|looped core:|expert cache layers" "$lg" | tail -3 | cut -c1-170 | sed 's/^/   /' | tee -a "$SUM"
say "  --- full window x4 first, fresh boot ---"
AB_URL="http://127.0.0.1:$port" LB_URL="http://127.0.0.1:$port" timeout 3000 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/on2.fw" 2>&1
say "  fw rc=$? $(grep -oE 'FULLWINDOW-PASS [0-9]+/[0-9]+|FAIL[^ ]*|warm [0-9] ok=[A-Za-z]+' "$OUT/on2.fw" | head -3 | tr "\n" " ")"
grep -E "^warm|^RESULT" "$OUT/on2.fw" | sed 's/^/   /' | tee -a "$SUM"
say "  --- 123K cells (pipelined rounds now carry the channels) ---"
AGG_URL="http://127.0.0.1:8096" AGG_MODEL=qwen3.8-flash-next-test LB_API_KEY=$KEY \
  AGG_OUT=/data/work/legion/aggarm-4sh.jsonl \
  timeout 3000 python3 eval/aggarm.py "4sh-on2" 123000 300 2>&1 | grep -E "^4sh-on2|agg" | tail -4 | sed 's/^/   /' | tee -a "$SUM"
say "  --- det x3 ---"
DETPORT=8096 LB_API_KEY=$KEY timeout 600 python3 det3.py 2>&1 | tail -3 | sed 's/^/   /' | tee -a "$SUM"
grep -aoE "WARN | ERROR " "$lg" | wc -l | sed 's/^/   warns+errors: /' | tee -a "$SUM"
$LANE 4 stop > /dev/null 2>&1
say "on2 done (lane down)"
