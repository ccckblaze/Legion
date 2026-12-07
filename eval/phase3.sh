#!/bin/bash
# phase3 - preliminary pass only (user directive 09:16: chain too long for the window).
# q4a3b loop two regimes on bin-share3.fix: 262K (det + fw n=1) then 1M (fw n=1).
# Precise arms (cells, fw x4 capacity, pipeoracle-old, ladder) are DEFERRED, not failed.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; SUM=$OUT/summary-phase3.txt; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
BIN=/data/work/legion/bin-share3.fix
[ -x "$BIN" ] || { say "NO BINARY - build failed"; tail -5 "$OUT/build-share3.log" | sed "s/^/   /" | tee -a "$SUM"; exit 3; }

say "== P1: q4a3b 262K regime (det + fw n=1; ladder/agg deferred) on bin-share3.fix"
Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=$BIN Q4_PORT=8095 \
  Q4_LADDER=0 Q4_AGG=0 Q4_FW_N=1 Q4_FW_TMO=3000 \
  bash eval/q4loop.sh > "$OUT/q4a3.out" 2>&1; say "  q4a3 rc=$?"
grep -aE "det3 rc|fullwindow rc|FULLWINDOW|panic|kv_cache_tokens|stage_mib" "$OUT/q4a3.out" | tail -8 | sed "s/^/   /" | tee -a "$SUM"

say "== P2: q4a3b 1M regime (host pool 1703936 -> total >= 1.88M ask, docs 30)"
Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=$BIN Q4_PORT=8095 \
  Q4_CTX=1048576 Q4_KVHOST=1703936 Q4_BUDGET=1310720 Q4_FW_TOTAL=1048576 Q4_FW_N=1 Q4_FW_GEN=256 \
  Q4_FW_TMO=8400 Q4_LADDER=0 Q4_AGG=0 \
  bash eval/q4loop.sh > "$OUT/q4b3.out" 2>&1; say "  q4b3 rc=$?"
grep -aE "det3 rc|fullwindow rc|FULLWINDOW|device_tokens|kv_cache_tokens|panic" "$OUT/q4b3.out" | tail -8 | sed "s/^/   /" | tee -a "$SUM"
say "PHASE3-DONE"
