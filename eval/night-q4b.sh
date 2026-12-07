#!/bin/bash
# Night batch 2026-12-07 -> 12-08: P5b (q4a3b 1M full window, knobs, AB_TIMEOUT fix) then
# p4 (qfn loop n=4x262K), then hand production back. Same discipline as phase5: every arm is
# independently rollback-able; the handback line always runs.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; SUM=$OUT/summary-night.txt; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
LANE=./legion-lane.sh
wait_health(){ for _ in $(seq 1 240); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health")" = 200 ] && return 0; sleep 3; done; return 1; }
deadline(){ [ "$(date +%H%M)" -ge 0600 ] && [ "$(date +%H%M)" -lt 1200 ] && return 0 || return 1; }

say "== NIGHT-A: P5b q4a3b 1M + knobs + tier reuse (AB_TIMEOUT 9600; P5 rc=3 was the 3600s client cap, not the engine)"
Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=/data/work/legion/bin-share3.fix Q4_PORT=8095 \
  Q4_CTX=1048576 Q4_KVHOST=1703936 Q4_BUDGET=1310720 Q4_FW_TOTAL=1048576 Q4_FW_N=1 Q4_FW_GEN=256 \
  Q4_AB_TMO=9600 Q4_FW_TMO=12600 Q4_LADDER=0 Q4_AGG=0 Q4_TIER=/data/cache/conv-tier-q4b5 \
  Q4_EXTRA="--no-expert-cache-fill-prompt-room --max-batch-tokens 4096" \
  bash eval/q4loop.sh > "$OUT/q4b6.out" 2>&1; say "  q4b6 rc=$?"
grep -aE "det3 rc|fullwindow rc|FULLWINDOW|warm [0-9]|RESULT|final hit" "$OUT/q4b6.out" | tail -8 | sed "s/^/   /" | tee -a "$SUM"
$LANE 4 stop >/dev/null 2>&1; sleep 3

if deadline; then
  say "== NIGHT-B: p4 qfn loop n=4x262K + knobs (port 8096, AB_TIMEOUT 9000; 06:00 guard)"
  LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh3-p3.env $LANE 4 restart > "$OUT/p4b.boot" 2>&1 || say "BOOT-FAIL(p4b)"
  wait_health 8096 || say "  health-timeout(p4b)"
  lg=$(ls -t logs/legion-4-*.log | head -1)
  AB_URL="http://127.0.0.1:8096" LB_URL="http://127.0.0.1:8096" LB_API_KEY=sk-lm-dev-loop AB_TIMEOUT=9000 \
    timeout 10800 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/p4b.fw" 2>&1
  say "  p4b rc=$? $(grep -oE 'FULLWINDOW-(PASS|FAIL)[^ ]*|warm [0-9] ok=[A-Za-z]+' "$OUT/p4b.fw" | head -6 | tr "\n" " ")"
  grep -E "^warm|^RESULT" "$OUT/p4b.fw" | sed "s/^/   /" | tee -a "$SUM"
  grep -acE "cudaMalloc failed|WARN out of VRAM" "$lg" | sed "s/^/   p4b OOM lines: /" | tee -a "$SUM"
  $LANE 4 stop >/dev/null 2>&1
else
  say "NIGHT-B skipped (past 06:00) - ledger"
fi

say "== handback: restoring 4-card production (lane.env)"
$LANE 4 restart > "$OUT/handback-night.boot" 2>&1 || say "HANDBACK-BOOT-FAIL"
wait_health 8090 && say "PROD-RESTORED health=200" || say "PROD-HEALTH-TIMEOUT - check handback-night.boot"
say "NIGHT-DONE"
