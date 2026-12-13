#!/bin/bash
# storm_nv.sh - one 4x131K cold storm on the bench port, sampling NVML counters throughout.
set -uo pipefail
cd /data/work/legion || exit 2
K=$(bash -c 'source lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL=http://127.0.0.1:8099 LB_API_KEY="$K" LB_MODEL=qwen3.8-flash-next-test
export AGG_MODEL=qwen3.8-flash-next-test
export S93_N=${S93_N:-4} S93_GEN=${S93_GEN:-300} CS_SEED=$(date +%s)
OUT=${NV_OUT:-/data/work/legion/f6/nvsamp-$(date +%H%M%S).jsonl}
SECS=${NV_SECS:-700}
LOG=/data/work/legion/f6/nvstorm-$(basename $OUT .jsonl).out
nohup python3.11 eval/nvsamp.py "$SECS" 5 "$OUT" > /tmp/nvsamp.log 2>&1 &
SP=$!
echo "$(date +%H:%M:%S) sampler pid=$SP out=$OUT"
python3.11 -u eval/s93storm.py nv-$(date +%H%M%S) 131072 > "$LOG" 2>&1
rc=$?
echo "$(date +%H:%M:%S) storm rc=$rc; tail -6 $LOG"
kill $SP 2>/dev/null
echo "STORMNV-DONE rc=$rc out=$OUT log=$LOG"
