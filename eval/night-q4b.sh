#!/bin/bash
# Night batch 2026-12-07 -> 12-08 (rev2: user reprioritised - full window is n=1 first; the n=4
# saturation arm is withdrawn until the sweet spot is inferred from n=1 VRAM/RAM distributions).
# NIGHT-A: P5b q4a3b 1M n=1 full window + knobs + memory distribution sampling.
# NIGHT-B: qfn-loop 262K n=1 full window + distribution sampling (06:00 guard).
# Then hand production back. Every arm is independently rollback-able; the handback line always runs.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; SUM=$OUT/summary-night.txt; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
LANE=./legion-lane.sh
wait_health(){ for _ in $(seq 1 240); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health")" = 200 ] && return 0; sleep 3; done; return 1; }
deadline(){ [ "$(date +%H%M)" -ge 0600 ] && [ "$(date +%H%M)" -lt 1200 ] && return 0 || return 1; }
sample(){ # sample LABEL PORT DURATION -> detached memsample, prints nothing
  setsid nohup bash eval/memsample.sh "$1" "$2" "$3" 15 >/dev/null 2>&1 &
  echo $! > "$OUT/memsample-$1.pid"; say "  sampler $1 (pid $(cat "$OUT/memsample-$1.pid"), port $2, ${3}s)"
}
stopsample(){ [ -e "$OUT/memsample-$1.stop" ] || touch "$OUT/memsample-$1.stop"; say "  sampler $1 stop requested"; }

say "== NIGHT-A: P5b q4a3b 1M + knobs + tier reuse (AB_TIMEOUT 9600; P5 rc=3 was the 3600s client cap, not the engine)"
rm -f "$OUT/memsample-p5b.stop"
( Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=/data/work/legion/bin-share3.fix Q4_PORT=8095 \
    Q4_CTX=1048576 Q4_KVHOST=1703936 Q4_BUDGET=1310720 Q4_FW_TOTAL=1048576 Q4_FW_N=1 Q4_FW_GEN=256 \
    Q4_AB_TMO=9600 Q4_FW_TMO=12600 Q4_LADDER=0 Q4_AGG=0 Q4_TIER=/data/cache/conv-tier-q4b5 \
    Q4_EXTRA="--no-expert-cache-fill-prompt-room --max-batch-tokens 4096" \
    bash eval/q4loop.sh > "$OUT/q4b6.out" 2>&1; echo $? > "$OUT/q4b6.rc" ) &
Q4PID=$!
wait_health 8095 && sample p5b 8095 0 || say "  NIGHT-A boot never answered - no samples"
wait $Q4PID; say "  q4b6 rc=$(cat "$OUT/q4b6.rc" 2>/dev/null || echo '?')"
stopsample p5b
grep -aE "det3 rc|fullwindow rc|FULLWINDOW|warm [0-9]|RESULT|final hit" "$OUT/q4b6.out" | tail -8 | sed "s/^/   /" | tee -a "$SUM"
$LANE 4 stop >/dev/null 2>&1; sleep 3
grep -c "," "$OUT/mem-p5b.csv" 2>/dev/null | sed "s/^/   p5b samples: /" | tee -a "$SUM"

if deadline; then
  say "== NIGHT-B: qfn-loop 262K n=1 full window + distribution (port 8096, AB_TIMEOUT 9000; 06:00 guard)"
  rm -f "$OUT/memsample-p4n1.stop"
  LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh3-p3.env $LANE 4 restart > "$OUT/p4n1.boot" 2>&1 || say "BOOT-FAIL(p4n1)"
  wait_health 8096 || say "  health-timeout(p4n1)"
  lg=$(ls -t logs/legion-4-*.log | head -1)
  sample p4n1 8096 0
  AB_URL="http://127.0.0.1:8096" LB_URL="http://127.0.0.1:8096" LB_API_KEY=sk-lm-dev-loop AB_TIMEOUT=9000 \
    timeout 9000 python3.11 eval/fullwindow.py run --n 1 --gen 512 --total 262144 > "$OUT/p4n1.fw" 2>&1
  say "  p4n1 rc=$? $(grep -oE 'FULLWINDOW-(PASS|FAIL)[^ ]*|warm [0-9] ok=[A-Za-z]+' "$OUT/p4n1.fw" | head -4 | tr "\n" " ")"
  grep -E "^warm|^RESULT" "$OUT/p4n1.fw" | sed "s/^/   /" | tee -a "$SUM"
  grep -acE "cudaMalloc failed|WARN out of VRAM" "$lg" | sed "s/^/   p4n1 OOM lines: /" | tee -a "$SUM"
  stopsample p4n1; sleep 20
  $LANE 4 stop >/dev/null 2>&1
else
  say "NIGHT-B skipped (past 06:00) - ledger"
fi

say "== handback: restoring 4-card production (lane.env)"
$LANE 4 restart > "$OUT/handback-night.boot" 2>&1 || say "HANDBACK-BOOT-FAIL"
wait_health 8090 && say "PROD-RESTORED health=200" || say "PROD-HEALTH-TIMEOUT - check handback-night.boot"
say "NIGHT-DONE"
