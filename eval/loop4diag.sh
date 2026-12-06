#!/bin/bash
# loop4diag - localize the 4-card looped-core fault (2026-12-06 21:50, docs/ac922-q4-loop-adapter.md §24).
#
# The 4-card arm died on its *first user request* (a ~185K needle), right after
# `expert cache lent to a long prompt ms=181`, with an illegal memory access reported by every
# device's synchronize - which names no kernel. The same shape on two cards served 10K, 30K and the
# 185K needle with zero faults, so the difference is the placement, not the fold: with 16 slots per
# card the pipeline is [prelude | pass 0 | pass 1 | coda], so the anchor crosses a stage boundary,
# and a long prompt lends every cache slot at once instead of leaving a kept set behind.
#
# One boot, escalating sizes, `CUDA_LAUNCH_BLOCKING=1` so the fault is reported at the launch that
# caused it (it costs throughput; this boot measures nothing but the crash point).
#
#   bash eval/loop4diag.sh                  cuts 0 270 1617 3500 (det, ~10K, ~60K, ~130K)
#   LD_CUTS="270 3500" bash eval/loop4diag.sh
#   LD_STAGE=0 bash eval/loop4diag.sh       the no-staging control: is lending the cause?
#   LD_LOOP=0  bash eval/loop4diag.sh       the no-loop control: is the fold the cause?
set -uo pipefail
cd /data/work/legion || exit 2

PORT=${LD_PORT:-8099}
BIN=${LD_BIN:-/data/work/legion/bin-loopq4}
CUTS=${LD_CUTS:-"0 270 1617 3500"}
STAGE=${LD_STAGE:-1}
LOOP=${LD_LOOP:-1}
DEPTH=${LD_DEPTH:-2}
BUNDLE=${LD_BUNDLE:-/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2}
MODEL=${LD_MODEL:-Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf}
MDIR=/data/models/LLM/legion-models
MKV=${LD_KV_VRAM:-196608}
MKH=${LD_KV_HOST:-884736}
MBUDGET=${LD_BUDGET:-983040}
TIER=/data/cache/conv-tier-ld
OUT=f5
mkdir -p "$OUT"
SUM=$OUT/summary-ld.txt; : > "$SUM"
KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-}"')
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
alive() { pgrep -f "serve.*--gpus 4" >/dev/null; }

export WPROD_CARDS=4
EXTRA=(--resident-window-budget "$MBUDGET" --prefill-keep-cache 0 --prefill-staging-reuse true)
[ "$LOOP" = 1 ] && EXTRA+=(--loop "$BUNDLE" --loop-depth "$DEPTH")
envl=(ENV:LEGION_MODEL_DIR=$MDIR ENV:LEGION_MODEL=$MODEL
      ENV:LEGION_KV_VRAM=$MKV ENV:LEGION_KV_HOST=$MKH
      ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=$STAGE ENV:LEGION_NVFP4_FUSED=1
      ENV:CUDA_LAUNCH_BLOCKING=1)
[ -z "${LD_STRIP:-}" ] || envl+=("ENV:LD_STRIP_UNUSED=1" "ENV:LEGION_STRIP=\"$LD_STRIP\"")

say "loop4diag stage=$STAGE loop=$LOOP cuts='$CUTS' port=$PORT bin=$(basename "$BIN")"
say "  booting (this stops the serving process for the diagnosis)"
rm -rf "$TIER"; mkdir -p "$TIER/blocks" "$TIER/states"
if ! bash eval/wprod.sh bench "$BIN" "$PORT" "${envl[@]}" "${EXTRA[@]}" > "$OUT/ld.boot" 2>&1; then
  say "BOOT-FAIL"; tail -14 "$OUT/ld.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 4
fi
lg=$(ls -t logs/legion-4-*.log | head -1)
say "  log=$(basename "$lg") pid=$(pgrep -f 'serve.*--gpus 4' | head -1)"
grep -aE "looped core|expert cache layers|memory plan part=|KV cache: a host" "$lg" \
  | tail -4 | cut -c1-200 | sed 's/^/   /' | tee -a "$SUM"

for cut in $CUTS; do
  if [ "$cut" = 0 ]; then
    say "--- det3r (six short prompts) ---"
    LB_URL="http://127.0.0.1:$PORT" LB_API_KEY="$KEY" timeout 900 python3.11 det3r.py \
      > "$OUT/ld.det" 2>&1
    say "  det rc=$?"; tail -3 "$OUT/ld.det" | sed 's/^/   /' | tee -a "$SUM"
  else
    say "--- needle cut=$cut (~$((cut * 121 / 3262))K tokens) ---"
    NU_URL="http://127.0.0.1:$PORT" NU_KEY="$KEY" NU_CUT="$cut" NU_MT=64 \
      timeout 1800 python3.11 "$OUT/needle2.py" > "$OUT/ld.n$cut" 2>&1
    say "  needle rc=$?"; tail -2 "$OUT/ld.n$cut" | cut -c1-260 | sed 's/^/   /' | tee -a "$SUM"
  fi
  if ! alive; then
    say "ENGINE-DIED at cut=$cut"
    n=$(grep -an "illegal memory access\|CUDA error\|panicked" "$lg" | head -1 | cut -d: -f1)
    [ -n "$n" ] && sed -n "$((n > 6 ? n - 6 : 1)),$((n + 8))p" "$lg" | cut -c1-190 | sed 's/^/   /' | tee -a "$SUM"
    break
  fi
done
say "  final: alive=$(alive && echo yes || echo no) faults=$(grep -acE 'illegal memory access' "$lg")"
if [ "${LD_KEEP:-0}" = 1 ]; then
  say "lane left up on $PORT - stop with ./legion-lane.sh 4 stop"
else
  ./legion-lane.sh 4 stop > /dev/null 2>&1
  say "diag done, lane down - production is NOT running: eval/wprod.sh restore"
fi
