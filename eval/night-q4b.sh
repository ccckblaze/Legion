#!/bin/bash
# Night batch 2026-12-07 -> 12-08 (rev3: the PP ladder decides first, per the user's priority -
# full window only after prefill speed approaches its limit; every window arm is n=1 with a
# VRAM/RAM distribution sampler; the n=4 saturation arm stays withdrawn).
#   Z0: prefill-chunk ladder on the q4a3b loop lane (512 is today's measured baseline: 133-165
#       tok/s cold, 1.2-1.7% roofline, ~103 MB/token of staged weights - a shape arm, not a
#       bandwidth wall, so bigger chunks should amortize the same reads over more tokens).
#   A : 1M n=1 cold prefill + revive at the winning chunk, sampled (the sweet-spot inference).
#   B : qfn-loop 262K n=1 FULLWINDOW + distribution, 06:00 guard.
# Then hand production back. Every arm is independently rollback-able; the handback always runs.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; SUM=$OUT/summary-night.txt; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
LANE=./legion-lane.sh
wait_health(){ for _ in $(seq 1 240); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$1/health")" = 200 ] && return 0; sleep 3; done; return 1; }
deadline(){ d=$((10#$(date +%H%M))); [ "$d" -ge 600 ] && [ "$d" -lt 1200 ]; }  # 06:00-11:59
sample(){ setsid nohup bash eval/memsample.sh "$1" "$2" "$3" 15 >/dev/null 2>&1 &
  echo $! > "$OUT/memsample-$1.pid"; say "  sampler $1 (pid $(cat "$OUT/memsample-$1.pid"), port $2, ${3}s)"; }
stopsample(){ touch "$OUT/memsample-$1.stop"; say "  sampler $1 stop requested"; }
pprate(){ # pprate <port> : the last deep prompt's prefill rate from the engine's own line
  local lg; lg=$(ls -t logs/legion-4-*.log | head -1)
  grep -a "request done" "$lg" 2>/dev/null | awk '$0 ~ /prompt_tokens=[0-9]{6}/' | tail -1 \
   | awk '{for(i=1;i<=NF;i++){if($i~/^prompt_tokens=/){split($i,a,"=");p=a[2]};if($i~/^prefill_seconds=/){split($i,b,"=");s=b[2]}}
       if(p>0&&s>0)printf "%.1f tok/s (prompt %d)",p/s,p}'
}

say "== NIGHT-Z0: prefill-chunk ladder, q4a3b loop 4 cards, 131K n=1 cold (baseline 512 measured today: 133-193)"
BEST=512; BESTPP=165
for CH in 1024 2048 4096 8192 12288; do
  d=$((10#$(date +%H%M))); [ "$d" -ge 2200 ] || [ "$d" -lt 100 ] || { say "  z0 ladder cut past 01:00 (NIGHT-A's window first)"; break; }
  MB=$([ "$CH" -le 4096 ] && echo 4096 || echo "$CH")  # the step budget must carry the chunk
  Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=/data/work/legion/bin-share3.fix Q4_PORT=8095 \
    Q4_CTX=1048576 Q4_KVHOST=1703936 Q4_BUDGET=1310720 Q4_DET=0 Q4_LADDER=0 Q4_AGG=0 \
    Q4_FW=probe Q4_FW_TMO=3300 Q4_TIER=/data/cache/conv-tier-z0c$CH \
    PROBE_CHARS=430000 PROBE_GEN=128 AB_TIMEOUT=3000 \
    Q4_EXTRA="--no-expert-cache-fill-prompt-room --max-batch-tokens $MB --prefill-chunk $CH" \
    bash eval/q4loop.sh > "$OUT/z0c$CH.out" 2>&1; say "  z0c$CH rc=$? (max-batch $MB)"
  PP=$(pprate); say "  z0c$CH cold PP: ${PP:-none}"
  grep -aE "WARN | ERROR |out of memory|cudaMalloc" "$OUT/z0c$CH.out" | tail -3 | cut -c1-160 | sed "s/^/    /" | tee -a "$SUM"
  V=$(echo "$PP" | grep -oE "^[0-9.]+"); V=${V:-0}
  awk -v a="$V" -v b="$BESTPP" 'BEGIN{exit !(a>b)}' && { BEST=$CH; BESTPP=$V; say "  -> new best chunk $CH (${V} tok/s)"; }
  rm -rf "/data/cache/conv-tier-z0c$CH"  # an arm's own tier only; the night never reuses ladder tiers
done
say "  Z0 winner: --prefill-chunk $BEST ($BESTPP tok/s vs 133-193 baseline)"

say "== NIGHT-A: 1M n=1 cold prefill + revive at chunk $BEST, sampled (sweet-spot inference data)"
rm -f "$OUT/memsample-p5b.stop"
( Q4_CARDS=4 Q4_AUTOSPLIT=1 Q4_SHARE=1 Q4_FUSED=1 Q4_BIN=/data/work/legion/bin-share3.fix Q4_PORT=8095 \
    Q4_CTX=1048576 Q4_KVHOST=1703936 Q4_BUDGET=1310720 Q4_DET=0 Q4_LADDER=0 Q4_AGG=0 \
    Q4_FW=probe Q4_FW_TMO=12600 Q4_TIER=/data/cache/conv-tier-q4b6 \
    PROBE_CHARS=3300000 PROBE_GEN=256 AB_TIMEOUT=12000 \
    Q4_EXTRA="--no-expert-cache-fill-prompt-room --max-batch-tokens 4096 --prefill-chunk $BEST" \
    bash eval/q4loop.sh > "$OUT/q4b6.out" 2>&1; echo $? > "$OUT/q4b6.rc" ) &
Q4PID=$!
wait_health 8095 && sample p5b 8095 0 || say "  NIGHT-A boot never answered - no samples"
wait $Q4PID; say "  q4b6 rc=$(cat "$OUT/q4b6.rc" 2>/dev/null || echo '?')"
stopsample p5b
grep -aE "probe rc|probe chars|request done|RESULT" "$OUT/q4b6.out" | tail -4 | sed "s/^/   /" | tee -a "$SUM"
PP=$(pprate); say "  NIGHT-A 1M cold PP at chunk $BEST: ${PP:-none} (was 133-165 at 512)"
$LANE 4 stop >/dev/null 2>&1; sleep 3
grep -c "," "$OUT/mem-p5b.csv" 2>/dev/null | sed "s/^/   p5b samples: /" | tee -a "$SUM"

if deadline; then
  say "== NIGHT-B: qfn-loop 262K n=1 FULLWINDOW + distribution (port 8096, AB_TIMEOUT 9000; 06:00 guard)"
  rm -f "$OUT/memsample-p4n1.stop"
  LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh3-p3.env $LANE 4 restart > "$OUT/p4n1.boot" 2>&1 || say "BOOT-FAIL(p4n1)"
  wait_health 8096 || say "  health-timeout(p4n1)"
  lg=$(ls -t logs/legion-4-*.log | head -1)
  sample p4n1 8096 0
  AB_URL="http://127.0.0.1:8096" LB_URL="http://127.0.0.1:8096" LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}" AB_TIMEOUT=9000 \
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
