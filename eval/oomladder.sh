#!/bin/bash
# 容量阶梯臂跑手: 起在 8099 (loopback, 生产够不到), 逐条满窗加压, 记 Ck 聚合 tg / 每卡显存谷值 / 溢出与崩溃.
# 用法: eval/oomladder.sh <ARM>   ARM in: prod|mb4096|res2048|res3584|ps1|ps1x1|ps1x2|ps1x3|nofill
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; PORT=8099; KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
OUT=/data/work/legion/f5; MID=qwen3.8-flash-next-test; LOGD=/data/work/legion/logs
WIN=${WIN:-262144}; DT=${DTOK:-200}; NM=${NMAX:-4}
CD=${CD:-/data/cache/conv-tier-p4full}
ARM=$1
SUM=$OUT/oom-$ARM.txt
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
delta(){ printf '%s\n' "$1" >> "lane-oom-$ARM.env"; }
sed -e "s#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk $CD#" lane.env > "lane-oom-$ARM.env"
case "$ARM" in
  prod)    : ;;
  mb4096)  delta 'export LEGION_MAX_BATCH=4096' ;;
  res2048) delta 'export LEGION_EXTRA="$LEGION_EXTRA --expert-cache-reserve-mib 2048"' ;;
  res3584) delta 'export LEGION_EXTRA="$LEGION_EXTRA --expert-cache-reserve-mib 3584"' ;;
  ps1)     delta 'export LEGION_EXTRA="$LEGION_EXTRA --prefill-slots 1"' ;;
  ps1x1)   delta 'export LEGION_EXTRA="$LEGION_EXTRA --prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768"' ;;
  ps1x2)   delta 'export LEGION_EXTRA="$LEGION_EXTRA --prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768 --spec-max-rows 6"' ;;
  ps1x3)   delta 'export LEGION_EXTRA="$LEGION_EXTRA --prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768 --spec-max-rows 8 --spec-gate-cost-model false"' ;;
  nofill)  delta 'export LEGION_EXTRA="$LEGION_EXTRA --no-expert-cache-fill-prompt-room"' ;;
  *)       say "unknown arm"; exit 1 ;;
esac
printf 'export LEGION_PORT=%s\nexport LEGION_HOST_BIND=127.0.0.1\n' "$PORT" >> "lane-oom-$ARM.env"
grep -q "^export LEGION_PORT=$PORT$" "lane-oom-$ARM.env" || { say "PORT-INJECT-FAIL"; exit 1; }
say "arm=$ARM tail=$(tail -4 lane-oom-$ARM.env | tr '\n' ' ')"
LEGION_LANE_ENV="lane-oom-$ARM.env" "$LANE" 4 stop >>"$SUM" 2>&1; sleep 5
LEGION_LANE_ENV="lane-oom-$ARM.env" "$LANE" 4 start > "$OUT/oom-$ARM.boot" 2>&1 || { say "BOOT-FAIL"; tail -5 "$OUT/oom-$ARM.boot" | tee -a "$SUM"; exit 1; }
for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "NO-HEALTH"; exit 1; }
ML=$(ls -t "$LOGD"/legion-4-*.log | head -1)
say "up; $(grep -aoE 'expert cache layers=[0-9]+ slots=[0-9]+ gib=[0-9.]+|VRAM after load used_mib=\[[^]]*\] free_mib=\[[^]]*\]' "$ML" | tail -2 | tr '\n' ' ')"
export LB_API_KEY=$KEY LB_URL="http://127.0.0.1:$PORT" AGG_MODEL=$MID AGG_SEED=${AGG_SEED:-20261208}
export OOM_OUT=$OUT/oom.jsonl OOM_LOGDIR=$LOGD
python3.11 eval/oombudget.py "oom-$ARM" "$WIN" "$DT" "$NM" >> "$SUM" 2>&1
say "done, log=$ML"
