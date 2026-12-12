#!/bin/bash
# phase5 - reordered around the user ask (q4a3b 1M MUST pass). p3 (n=2 262K + knob) was already
# running when phase4 was detached; we harvest its file, then run P5, then guarded p4, then handback.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; SUM=$OUT/summary-phase5.txt; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
LANE=./legion-lane.sh
wait_health(){ for _ in $(seq 1 240); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health")" = 200 ] && return 0; sleep 3; done; return 1; }
say "== wait for the detached p3 (n=2 262K + knob) to finish"
while pgrep -f "fullwindow.py run --n 2 --gen 512 --total 262144" >/dev/null; do sleep 30; done
grep -E "^warm|^RESULT|FULLWINDOW" "$OUT/pp3.fw" 2>/dev/null | tail -6 | sed "s/^/   /" | tee -a "$SUM"
grep -acE "cudaMalloc failed" "$(ls -t logs/legion-4-*.log | head -1)" | sed "s/^/   p3-boot OOM lines: /" | tee -a "$SUM"
$LANE 4 stop >/dev/null 2>&1; sleep 3

say "== P5: q4a3b 1M regime + --no-expert-cache-fill-prompt-room + max-batch 4096 (docs 31)"
Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=/data/work/legion/bin-share3.fix Q4_PORT=8095   Q4_CTX=1048576 Q4_KVHOST=1703936 Q4_BUDGET=1310720 Q4_FW_TOTAL=1048576 Q4_FW_N=1 Q4_FW_GEN=256   Q4_FW_TMO=5400 Q4_LADDER=0 Q4_AGG=0 Q4_TIER=/data/cache/conv-tier-q4b5   Q4_EXTRA="--no-expert-cache-fill-prompt-room --max-batch-tokens 4096"   bash eval/q4loop.sh > "$OUT/q4b5.out" 2>&1; say "  q4b5 rc=$?"
grep -aE "det3 rc|fullwindow rc|FULLWINDOW|kv_cache_tokens|cudaMalloc|panic|prompt steps" "$OUT/q4b5.out" | tail -6 | sed "s/^/   /" | tee -a "$SUM"

if [ "$(date +%H%M)" -lt 1330 ]; then
  say "== P4-guarded: fw n=4 262K + knob (the executed-arm re-ask)"
  LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh3-p3.env $LANE 4 restart > "$OUT/p4.boot" 2>&1 || say "BOOT-FAIL(p4)"
  wait_health 8096 || say "  health-timeout(p4)"
  lg=$(ls -t logs/legion-4-*.log | head -1)
  AB_URL="http://127.0.0.1:8096" LB_URL="http://127.0.0.1:8096" LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"     timeout 2700 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/p4.fw" 2>&1
  say "  p4 rc=$? $(grep -oE 'FULLWINDOW-(PASS|FAIL)[^ ]*|warm [0-9] ok=[A-Za-z]+' "$OUT/p4.fw" | head -5 | tr "\n" " ")"
  grep -E "^warm|^RESULT" "$OUT/p4.fw" | sed "s/^/   /" | tee -a "$SUM"
  grep -acE "cudaMalloc failed" "$lg" | sed "s/^/   p4 OOM lines: /" | tee -a "$SUM"
  $LANE 4 stop >/dev/null 2>&1
else
  say "p4 SKIPPED (past 13:30) - ledger"
fi

say "== handback: restoring 4-card production (lane.env)"
$LANE 4 restart > "$OUT/handback.boot" 2>&1 || say "HANDBACK-BOOT-FAIL"
wait_health 8090 && say "PROD-RESTORED health=200" || say "PROD-HEALTH-TIMEOUT - check handback.boot"
say "PHASE5-DONE"
