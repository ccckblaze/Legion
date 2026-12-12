#!/bin/bash
# NVFP4 深窗 PP 单变量臂: 一次冷满窗 prefill 就是量尺 (wall 秒 + prefill_model_gb + 溢出/崩溃计数).
# 用法: eval/pparm.sh <ARM>   见 case 表. 每臂用不同 AGG_SEED => 必冷.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; PORT=8099; KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
OUT=/data/work/legion/f5; MID=qwen3.8-flash-next-test; LOGD=/data/work/legion/logs
WIN=${WIN:-262144}; DT=${DTOK:-200}
CD=/data/cache/conv-tier-pp
ARM=$1
SUM=$OUT/pp-$ARM.txt
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
delta(){ printf '%s\n' "$1" >> "lane-pp-$ARM.env"; }
sed -e "s#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk $CD#" lane.env > "lane-pp-$ARM.env"
case "$ARM" in
  p0)    : ;;                                                        # 现产形基线 keep0/micro1024/mb8192/res1024
  p1)    delta 'export LEGION_EXTRA="$LEGION_EXTRA --prefill-keep-cache 4096"' ;;
  p2)    delta 'export LEGION_LONG_MICRO=4096' ;;
  p3)    sed -i -e "s#--prefill-keep-cache 0 ##" "lane-pp-$ARM.env" ;; # 去掉 keep0, 用 load 期实测量
  p4)    delta 'export LEGION_LONG_MICRO=4096'; delta 'export LEGION_MAX_BATCH=4096'; delta 'export LEGION_EXTRA="$LEGION_EXTRA --expert-cache-reserve-mib 2048"' ;;
  p5)    sed -i -e "s#--prefill-keep-cache 0 ##" "lane-pp-$ARM.env"; delta 'export LEGION_MAX_BATCH=4096'; delta 'export LEGION_EXTRA="$LEGION_EXTRA --expert-cache-reserve-mib 2048"' ;;
  pA)    delta 'export LEGION_EXTRA="$LEGION_EXTRA --long-dataflow-async"' ;;  # its own docs: same kernels/bytes, same outputs
  pB)    sed -i -e "s#--prefill-keep-cache 0 ##" "lane-pp-$ARM.env"; delta 'export LEGION_EXTRA="$LEGION_EXTRA --long-dataflow-async"' ;;
  # The two NVFP4 delivery levers (docs/ac922-nvfp4-residency.md R5j/R5n, z1.txt: a 79,256-token cold
  # pass 124 s at S0F0 against 53 s at S1F1, which is the UD reference's rate). They are env, not argv,
  # so every PP arm since has measured the unfused `mul_mat_id` path without saying so.
  pS)    delta 'export LEGION_NVFP4_STAGE=1' ;;
  pF)    delta 'export LEGION_NVFP4_FUSED=1' ;;
  pSF)   delta 'export LEGION_NVFP4_STAGE=1'; delta 'export LEGION_NVFP4_FUSED=1' ;;
  *)     say "unknown arm"; exit 1 ;;
esac
printf 'export LEGION_PORT=%s\nexport LEGION_HOST_BIND=127.0.0.1\n' "$PORT" >> "lane-pp-$ARM.env"
grep -q "^export LEGION_PORT=$PORT$" "lane-pp-$ARM.env" || { say "PORT-INJECT-FAIL"; exit 1; }
say "arm=$ARM keep0=$(grep -c 'prefill-keep-cache 0' lane-pp-$ARM.env) micro=${ARM}"
LEGION_LANE_ENV="lane-pp-$ARM.env" "$LANE" 4 stop >>"$SUM" 2>&1; sleep 5
LEGION_LANE_ENV="lane-pp-$ARM.env" "$LANE" 4 start > "$OUT/pp-$ARM.boot" 2>&1 || { say "BOOT-FAIL"; tail -5 "$OUT/pp-$ARM.boot" | tee -a "$SUM"; exit 1; }
for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "NO-HEALTH"; exit 1; }
ML=$(ls -t "$LOGD"/legion-4-*.log | head -1)
# An env lever that silently failed to reach the process is the failure mode this whole ticket came
# from (edge5-qfn_nvfp4_f1 booted with FUSED in lane.env and never printed the op's line), so name
# both halves of the wiring beside the shape: what the process env holds, and what the engine said.
BPID=$(pgrep -f "serve.*--port $PORT" | head -1)
say "up; fused_env=$(tr '\0' '\n' < /proc/$BPID/environ | grep -oE 'LEGION_NVFP4_(STAGE|FUSED|CACHE)=[01]' | tr '\n' ',') fused_op=$(grep -ac 'expert fused' "$ML") $(grep -aoE 'expert cache layers=[0-9]+ slots=[0-9]+ gib=[0-9.]+|VRAM after load used_mib=\[[^]]*\] free_mib=\[[^]]*\]' "$ML" | tail -2 | tr '\n' ' ')"
SEED=$((7000000 + $(printf "%s" "$ARM" | cksum | cut -d" " -f1) % 100000))
export LB_API_KEY=$KEY LB_URL="http://127.0.0.1:$PORT" AGG_MODEL=$MID AGG_SEED=$SEED
export OOM_OUT=$OUT/pp.jsonl OOM_LOGDIR=$LOGD
python3.11 eval/oombudget.py "pp-$ARM" "$WIN" "$DT" 1 >> "$SUM" 2>&1
# C1 above lands inside the refill window a deep pass leaves behind, so it is not the arm's decode
# rate; replay the same prompt at a depth the boot already holds and report the ramp.
CS_SEED=${CS_SEED:-20261208} TG_URL="http://127.0.0.1:$PORT" TG_KEY=$KEY TG_MODEL=$MID TG_WIN=$WIN \
  TG_TOKENS=$DT TG_GAP=${TG_GAP:-15} python3.11 eval/tgsteady.py ${TG_REPS:-4} >> "$SUM" 2>&1
# 从引擎日志取该次冷灌的字节账
PF=$(grep -aE "request done prompt_tokens=$(python3.11 -c "print($WIN-300)" 2>/dev/null)" "$ML" | tail -1)
say "prefill_model_gb=$(printf '%s' "$PF" | grep -aoE 'prefill_model_gb=[0-9.]+' | head -1) seconds=$(printf '%s' "$PF" | grep -aoE 'seconds=[0-9.]+' | head -1)"
say "spill=$(grep -ac 'spills into host memory' "$ML") oom=$(grep -acE 'CUDA error: out of memory|cudaMalloc failed' "$ML") longmicro=$(grep -acE 'micro-chunks capped' "$ML") done log=$ML"
