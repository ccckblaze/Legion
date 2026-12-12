#!/bin/bash
# phase4 - the compute-room knob, decided from the P2 log (docs 31): the engine itself says
# "expert cache takes the prompt steps' compute room (... --no-expert-cache-fill-prompt-room keeps
# it)", and the 1M arm's OOM ladder grows with the context (299->367 MiB, devices 2/3) - the same
# wall that executed fw4-rerun. So P3 re-asks the capacity questions WITH the knob: n=2 x 262144,
# fresh boot, its own conv-tier (no CACHED contamination). Guarded n=4 x 262144 next. Hard clock:
# at 14:40 everything is stopped and the 4-card production is restored, pass or not.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; SUM=$OUT/summary-phase4.txt; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
LANE=./legion-lane.sh; ENVF=/data/work/legion/eval/lane-4sh3-p3.env
wait_health(){ for _ in $(seq 1 220); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:8096/health")" = 200 ] && return 0; sleep 3; done; return 1; }
arm(){ # $1=n $2=timeout
  $LANE 4 stop >/dev/null 2>&1; sleep 3
  LEGION_LANE_ENV=$ENVF $LANE 4 restart > "$OUT/p$3.boot" 2>&1 || { say "BOOT-FAIL($3)"; tail -15 "$OUT/p$3.boot" | sed "s/^/   /" | tee -a "$SUM"; return 5; }
  wait_health 8096 || { say "HEALTH-TIMEOUT($3)"; return 6; }
  lg=$(ls -t logs/legion-4-*.log | head -1); say "  boot=$lg"
  grep -aE "expert cache layers|KV cache: a host tier|prompt steps" "$lg" | tail -3 | cut -c1-190 | sed "s/^/   /" | tee -a "$SUM"
  AB_URL="http://127.0.0.1:8096" LB_URL="http://127.0.0.1:8096" LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}" \
    timeout $2 python3.11 eval/fullwindow.py run --n $1 --gen 512 --total 262144 > "$OUT/p$3.fw" 2>&1
  local rc=$?; say "  fw n=$1 rc=$rc $(grep -oE 'FULLWINDOW-(PASS|FAIL)[^ ]*|warm [0-9] ok=[A-Za-z]+' "$OUT/p$3.fw" | head -4 | tr "\n" " ")"
  grep -E "^warm|^RESULT" "$OUT/p$3.fw" | sed "s/^/   /" | tee -a "$SUM"
  grep -acE "cudaMalloc failed" "$lg" | sed "s/^/   OOM lines: /" | tee -a "$SUM"
  grep -aE "step timing" "$lg" | tail -1 | cut -c1-150 | sed "s/^/   last-step /" | tee -a "$SUM"
  return $rc
}
for i in $(seq 1 170); do grep -q PHASE3-DONE "$OUT/summary-phase3.txt" 2>/dev/null && break; sleep 60; done
grep -q PHASE3-DONE "$OUT/summary-phase3.txt" 2>/dev/null || say "WARN no PHASE3-DONE yet - continuing on the clock anyway"
[ "$(date +%H%M)" -lt 1315 ] && { say "== P3: fw n=2 262K on the compute-room knob"; arm 2 3000 p3; say "  p3 rc=$?"; } || say "P3 SKIPPED (past 13:15)"
[ "$(date +%H%M)" -lt 1405 ] && { say "== P4: fw n=4 262K on the compute-room knob (the executed arm, re-asked)"; arm 4 3000 p4; say "  p4 rc=$?"; } || say "P4 SKIPPED (past 14:05)"
$LANE 4 stop >/dev/null 2>&1
say "== handback: restoring 4-card production (lane.env)"
$LANE 4 restart > "$OUT/handback.boot" 2>&1 || say "HANDBACK-BOOT-FAIL"
for _ in $(seq 1 120); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)" = 200 ] && break; sleep 3; done
[ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)" = 200 ] && say "PROD-RESTORED health=200" || say "PROD-HEALTH-TIMEOUT - check handback.boot"
say "PHASE4-DONE"
