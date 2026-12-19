#!/bin/bash
# loop-tax decomposition, 2 dev cards: {loop, noloop} x {MTP, no-draft}. Same fixtures, greedy.
# Reads: tg per band, decode step_ms from LEGION_DEBUG_STEP_TIMING, hit_rate/swaps lines.
# Loopback only (8096-8099), fresh conv-tier per arm, never lane.env, never the production port.
set -uo pipefail
cd /data/work/legion || exit 9
KEY=$(cat /data/work/legion/eval/.ljkey 2>/dev/null || echo "sk-lm-yV9kn5x2:dOoZ2z9WRL8F3K4mjZvP")
BIN=${LJ_BIN:-/data/work/legion/bin-ljprobe}
OUT=/data/work/legion/f5/lj2
BUNDLE=/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2
mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "NO-BIN $BIN"; exit 8; }

free2() {
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " '$1==2||$1==5 {print $1" "$2}'
}
echo "GPU2/5 used-MiB: $(free2 | tr '\n' ' ')"
busy=$(free2 | awk '{if ($2+0 > 2000) c++} END {print c+0}')
if [ "$busy" -gt 0 ]; then echo "ABORT: a dev card is busy (>2000 MiB)"; exit 7; fi

# arm spec: name|loop(0/1)|drafter(file or none)
for SPEC in "nl|0|mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" "nln|0|none" "l|1|mtp-qfn-loop64-Q8_0.gguf" "ln|1|none"; do
  N=${SPEC%%|*}; R=${SPEC#*|}; L=${R%%|*}; H=${R##*|}
  case "$N" in nl) A=0;; nln) A=1;; l) A=2;; ln) A=3;; esac
  PORT=$((8096 + A))
  ENVF=/data/work/legion/lane-devl2-$N.env
  {
    echo "export LEGION_API_KEY=$KEY"
    echo "export LEGION_MODEL=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf"
    echo "export LEGION_MODEL_DIR=/data/models/LLM/legion-models"
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_STATE=/tmp/legion-lane-l2$N.state"
    echo "export LEGION_PIDF=/data/work/legion/logs/lane-l2$N.pid"
    echo "export LEGION_NVFP4_CACHE=1"
    echo "export LEGION_EXPERT_CACHE_GIB=4.0"
    echo "export LEGION_MAX_BATCH=4096"
    echo "export LEGION_CTX=32768"
    echo "export LEGION_KV_VRAM=98304"
    echo "export LEGION_KV_HOST=262144"
    if [ "$H" != none ]; then
      echo "export LEGION_USE_DRAFTER=1"
      echo "export LEGION_SPEC_MODE=mtp"
      echo "export LEGION_DRAFTER=$H"
    fi
    echo "export LEGION_DEBUG_STEP_TIMING=1"
    LOOPF=""
    if [ "$L" = 1 ]; then LOOPF="--loop $BUNDLE --loop-depth 2"; fi
    echo "export LEGION_EXTRA=\"$LOOPF --conv-disk /data/cache/conv-tier-l2$N --conv-disk-gib 16 --undeclared-tool-calls call\""
    echo "export RUST_LOG=info"
  } > "$ENVF"
  rm -rf "/data/cache/conv-tier-l2$N"; mkdir -p "/data/cache/conv-tier-l2$N"
  echo "=== ARM $N (loop=$L drafter=$H port=$PORT) $(date +%T)"
  LEGION_LANE_ENV="$ENVF" ./legion-lane.sh 2 restart > "$OUT/boot-$N.log" 2>&1
  rc=$?
  LOG=$(ls -t /data/work/legion/logs/legion-2-*.log 2>/dev/null | head -1)
  echo "restart rc=$rc log=$LOG"
  if [ "$rc" -ne 0 ]; then tail -20 "$OUT/boot-$N.log"; LEGION_LANE_ENV="$ENVF" ./legion-lane.sh 2 stop >/dev/null 2>&1; exit 6; fi
  grep -m1 "looped core\|node fuse" "$LOG" | cut -c1-150
  python3.11 /data/work/legion/eval/ljreq.py "$PORT" "arm-$N" "$OUT" "$KEY" 2>&1 | tail -6
  echo "decode-step-ms:"
  grep "decode step timing" "$LOG" | grep -o "rows=1 verify=[a-z]* step_ms=[0-9.]*" | awk -F= '{print $3}' | sort -n | awk '{v[NR]=$1} END {if (NR) printf "  n=%d med=%.1f\n", NR, v[int((NR+1)/2)]}'
  grep -o "hit_rate=[0-9.]*" "$LOG" | tail -2 | tr '\n' ' '; echo
  cp -f "$LOG" "$OUT/engine-$N.log"
  LEGION_LANE_ENV="$ENVF" ./legion-lane.sh 2 stop > "$OUT/stop-$N.log" 2>&1
  sleep 8
done
echo "=== TEXT SHAS ==="
sha256sum "$OUT"/arm-*.txt 2>/dev/null
echo "PROD-8090 $(curl -s -o /dev/null -w "%{http_code}" -m 5 http://127.0.0.1:8090/health)"
echo "LJ2-DONE $(date +%T)"
