#!/bin/bash
# loop-migrate P0 arm run: ONE binary, LEGION_DEBUG_LORA_JOINED=0 vs 1, 2 dev cards, greedy.
# Gate: the arm's completion text must be byte-identical (the joined rows keep each member's bits,
# so adding the adapter after the run must not move a bit). Signal: per-step and tg deltas.
# Loopback only, never the production port, never lane.env.
set -uo pipefail
cd /data/work/legion || exit 9
KEY=$(cat /data/work/legion/eval/.ljkey 2>/dev/null || echo "sk-lm-yV9kn5x2:dOoZ2z9WRL8F3K4mjZvP")
BIN=${LJ_BIN:-/data/work/legion/bin-lorajoined}
OUT=/data/work/legion/f5/lj
ARMS=${LJ_ARMS:-"0 1"}
BUNDLE=${LJ_BUNDLE:-/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2}
HEAD=${LJ_HEAD:-mtp-qfn-loop64-Q8_0.gguf}
mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "NO-BIN $BIN"; exit 8; }

free2() {  # cards 2 and 5 must be idle (a stray lane leaks GPUs; see legion-lane.sh's PIDF note)
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " '$1==2||$1==5 {print $1" "$2}'
}
echo "GPU2/5 used-MiB: $(free2 | tr '\n' ' ')"
busy=$(free2 | awk '{if ($2+0 > 2000) c++} END {print c+0}')
if [ "$busy" -gt 0 ]; then echo "ABORT: a dev card is busy (>2000 MiB)"; exit 7; fi

for A in $ARMS; do
  PORT=$((8096 + A))
  ENVF=/data/work/legion/lane-devlj-$A.env
  cat > "$ENVF" <<EOF
export LEGION_API_KEY=$KEY
export LEGION_MODEL=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
export LEGION_MODEL_DIR=/data/models/LLM/legion-models
export LEGION_BIN=$BIN
export LEGION_HOST_BIND=127.0.0.1
export LEGION_PORT=$PORT
export LEGION_STATE=/tmp/legion-lane-lj$A.state
export LEGION_PIDF=/data/work/legion/logs/lane-lj$A.pid
export LEGION_NVFP4_CACHE=1
export LEGION_EXPERT_CACHE_GIB=4.0
export LEGION_MAX_BATCH=4096
export LEGION_CTX=32768
export LEGION_KV_VRAM=98304
export LEGION_KV_HOST=262144
export LEGION_USE_DRAFTER=1
export LEGION_SPEC_MODE=mtp
export LEGION_DRAFTER=$HEAD
export LEGION_DEBUG_STEP_TIMING=1
export LEGION_DEBUG_LORA_JOINED=$A
export LEGION_EXTRA="--loop $BUNDLE --loop-depth 2 --conv-disk /data/cache/conv-tier-lj$A --conv-disk-gib 16 --undeclared-tool-calls call"
export RUST_LOG=info
EOF
  rm -rf "/data/cache/conv-tier-lj$A"; mkdir -p "/data/cache/conv-tier-lj$A"
  echo "=== ARM $A (port $PORT, joined=$A) $(date +%T)"
  LEGION_LANE_ENV="$ENVF" ./legion-lane.sh 2 restart > "$OUT/boot-$A.log" 2>&1
  rc=$?
  LOG=$(ls -t /data/work/legion/logs/legion-2-*.log 2>/dev/null | head -1)
  echo "restart rc=$rc log=$LOG"
  if [ "$rc" -ne 0 ]; then tail -20 "$OUT/boot-$A.log"; LEGION_LANE_ENV="$ENVF" ./legion-lane.sh 2 stop >/dev/null 2>&1; exit 6; fi
  grep -m1 "looped core\|loop share" "$LOG" | cut -c1-160
  grep -m1 "node fuse" "$LOG" | cut -c1-150
  python3.11 /data/work/legion/eval/ljreq.py "$PORT" "arm$A" "$OUT" "$KEY" 2>&1 | tail -6
  # the joined-run counter: how many runs the model built, and whether adapters landed
  grep -c "step timing\|step_ms" "$LOG" 2>/dev/null | sed "s/^/steplines=/"
  cp -f "$LOG" "$OUT/engine-$A.log"
  LEGION_LANE_ENV="$ENVF" ./legion-lane.sh 2 stop > "$OUT/stop-$A.log" 2>&1
  sleep 8
done

echo "=== COMPARE ==="
sha256sum "$OUT"/arm0.txt "$OUT"/arm1.txt 2>/dev/null
if [ -s "$OUT/arm0.txt" ] && [ -s "$OUT/arm1.txt" ]; then
  if cmp -s "$OUT/arm0.txt" "$OUT/arm1.txt"; then echo "BITWISE-EQUAL yes"; else echo "BITWISE-EQUAL NO"; diff "$OUT/arm0.txt" "$OUT/arm1.txt" | head -6; fi
fi
echo "PROD-8090 $(curl -s -o /dev/null -w "%{http_code}" -m 5 http://127.0.0.1:8090/health)"
echo "LJAR-DONE $(date +%T)"
