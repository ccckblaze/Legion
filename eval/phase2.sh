#!/bin/bash
# phase2 - the fixed-binary pass over the queue the FAST chain could not (docs 28.7/30):
# q4a3b's two regimes on bin-share3.fix (the lm.rs MAX_STAGES clamp), then the 123K cells on
# the loop channel (the pipelined-round evidence the old on2 arm lost to its 3000s timeout -
# the warm alone needs ~4x1070s), then the fresh-boot 4x262K capacity ask. The last two steps
# are guarded by the clock: past their hour they report DEFERRED, not overrun the handover.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; SUM=$OUT/summary-phase2.txt; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
BIN=/data/work/legion/bin-share3.fix
[ -x "$BIN" ] || { say "NO BINARY - build failed"; tail -5 "$OUT/build-share3.log" | sed 's/^/   /' | tee -a "$SUM"; exit 3; }
deadline(){ [ "$(date +%H%M)" -lt "$1" ]; }
wait_health(){ for _ in $(seq 1 220); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health")" = 200 ] && return 0; sleep 3; done; return 1; }

say "== q4a3b 262K regime on bin-share3 (det + ladder + fw n=1)"
Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=$BIN Q4_PORT=8095 Q4_AGG=0 Q4_FW_N=1 Q4_FW_TMO=3600 \
  bash eval/q4loop.sh > "$OUT/q4a2.out" 2>&1; say "  q4a2 rc=$?"
grep -aE "det3 rc|ladder rc|fullwindow rc|FULLWINDOW|hit_rate|stage_mib|panic" "$OUT/q4a2.out" | tail -8 | sed 's/^/   /' | tee -a "$SUM"

say "== q4a3b 1M regime (pool dev ~251K + host 1703936 ~= 1.95M >= the 1.88M ask, docs 30)"
Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=$BIN Q4_PORT=8095 \
  Q4_CTX=1048576 Q4_KVHOST=1703936 Q4_BUDGET=1310720 Q4_FW_TOTAL=1048576 Q4_FW_N=1 Q4_FW_GEN=256 \
  Q4_FW_TMO=10800 Q4_AGG=0 Q4_LADDER=0 \
  bash eval/q4loop.sh > "$OUT/q4b2.out" 2>&1; say "  q4b2 rc=$?"
grep -aE "det3 rc|fullwindow rc|FULLWINDOW|kv cache|device_tokens|budget=|panic|positions" "$OUT/q4b2.out" | tail -8 | sed 's/^/   /' | tee -a "$SUM"

if deadline 1420; then
  say "== 123K cells on bin-share3 (C4 per-stream balance vs the old arm's [6.55,10.65,11.47,11.48])"
  LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh3.env ./legion-lane.sh 4 restart > "$OUT/on2b.boot" 2>&1 \
    || { say "BOOT-FAIL(on2b)"; tail -20 "$OUT/on2b.boot" | sed 's/^/   /' | tee -a "$SUM"; }
  wait_health 8096 || say "  health-timeout(on2b)"
  lg=$(ls -t logs/legion-4-*.log | head -1); say "  log=$(basename "$lg")"
  grep -aE "loop share:|expert cache layers" "$lg" | tail -2 | cut -c1-150 | sed 's/^/   /' | tee -a "$SUM"
  AGG_URL="http://127.0.0.1:8096" AGG_MODEL=qwen3.8-flash-next-test LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}" \
    AGG_OUT=/data/work/legion/aggarm-4sh.jsonl \
    timeout 6300 python3 eval/aggarm.py "4sh-on3" 123000 300 > "$OUT/on2b.cells" 2>&1
  say "  cells rc=$?"; tail -6 "$OUT/on2b.cells" | sed 's/^/   /' | tee -a "$SUM"
  ./legion-lane.sh 4 stop > /dev/null 2>&1
else
  say "cells DEFERRED (past 14:20)"
fi

if deadline 1350; then
  say "== fw x4 262144 fresh boot on bin-share3 (the capacity ask, 7200s budget)"
  LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh3.env ./legion-lane.sh 4 restart > "$OUT/fw4b.boot" 2>&1 \
    || { say "BOOT-FAIL(fw4b)"; tail -20 "$OUT/fw4b.boot" | sed 's/^/   /' | tee -a "$SUM"; }
  wait_health 8096 || say "  health-timeout(fw4b)"
  AB_URL="http://127.0.0.1:8096" LB_URL="http://127.0.0.1:8096" LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}" \
    timeout 7200 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/fw4b.fw" 2>&1
  say "  fw4b rc=$? $(grep -oE 'FULLWINDOW-(PASS|FAIL)[^ ]*|warm [0-9] ok=[A-Za-z]+|held_edge[^ ]*' "$OUT/fw4b.fw" | head -5 | tr '\n' ' ')"
  grep -aoE "cudaMalloc failed: out of memory" "$(ls -t logs/legion-4-*.log | head -1)" | wc -l | sed 's/^/   OOM lines: /' | tee -a "$SUM"
  ./legion-lane.sh 4 stop > /dev/null 2>&1
else
  say "fw4b DEFERRED (past 13:50)"
fi
say "PHASE2-DONE"
