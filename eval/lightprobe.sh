#!/bin/bash
# lightprobe - GPU5 lane: light-row admission channel A/B (arms: start|storm|parse|stop|status)
#   LIGHT=0|1 [EXTRA_ARGS=...] [BIN=...] ./lightprobe.sh start
cd /data/work/legion || exit 2
KEY=sk-lm-yV9kn5x2:dOoZ2z9WRL8F3K4mjZvP
MODEL=/data/models/LLM/legion-models/Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
DRAFT=/data/models/LLM/legion-models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf
BIN=${BIN:-/data/work/legion/bin-lightadmit}
LIGHT=${LIGHT:-0}
LOGD=f5/lightprobe; mkdir -p $LOGD
PORT=8194
EXTRA=${EXTRA_ARGS:-}
if [ "$LIGHT" != "0" ]; then EXTRA="$EXTRA --prefill-light $LIGHT"; fi
case "${1:-status}" in
start)
  pkill -f "[l]p-serve" 2>/dev/null; pkill -f "[s]erve.*--port $PORT" 2>/dev/null; sleep 6
  LOG=$LOGD/boot-$(date +%H%M%S)-l$LIGHT.log
  echo "$LOG" > /tmp/lp-log-path
  cat > /tmp/lp-serve.sh <<INNER
nice -n 10 env CUDA_VISIBLE_DEVICES=5 $BIN serve \\
  --model $MODEL --gpus 1 --device cuda --port $PORT --host 127.0.0.1 \\
  --api-key $KEY --served-model-name qwen3.8-flash-next-test \\
  --experts cache --max-seqs 6 --ctx-size 262144 --kv-cache-tokens 65536 --kv-host-tokens 524288 --expert-cache-reserve-mib 1024 \\
  --qsa-attn-chain --qsa-scores-tc --ple-ops --weights-fp16 load --weights-fp16-gates --hc-fuse \\
  --spec mtp --spec-draft $DRAFT \\
  --no-expert-cache-fill-prompt-room \\
  --prefill-slots 2 --prefill-chunk 2048 --max-batch-tokens 4096 \\
  --resident-window-budget 524288 \\
  --cache-type-k q8_0 --cache-type-v q8_0 \\
  --conv-disk /data/cache/conv-tier-light --conv-disk-gib 64 --conv-disk-ttl-min 0 \\
  $EXTRA \\
  >> $LOG 2>&1
INNER
  nohup bash /tmp/lp-serve.sh >/dev/null 2>&1 < /dev/null &
  echo "log=$LOG light=$LIGHT bin=$BIN"
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health -H "Authorization: Bearer $KEY" | grep -q ok && break; sleep 3; done
  curl -s -m 3 http://127.0.0.1:$PORT/health -H "Authorization: Bearer $KEY" | head -c 120; echo
  ;;
storm)
  LOG=$(cat /tmp/lp-log-path)
  ( python3 eval/peakload.py $PORT "$KEY" 4 120000 64 0 911001 > $LOG.storm1.out 2>&1 ) &
  P1=$!
  sleep 8
  python3 eval/peakload.py $PORT "$KEY" 4 2400 96 1 911501 --prefix-len=2048 > $LOG.storm2.out 2>&1
  wait $P1
  grep -c "light row admitted" $LOG | xargs echo light_admits=
  ;;
parse)
  LOG=$(cat /tmp/lp-log-path)
  python3 - "$LOG" << "PYEOF"
import re, sys
log = open(sys.argv[1], errors="ignore").read()
rows = re.findall(r"request done prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+) queue_ms=([\d.]+) seconds=([\d.]+)", log)
cold = [r for r in rows if int(r[0]) > 50000]
warm = [r for r in rows if int(r[0]) <= 50000]
def med(xs):
    xs = sorted(xs); n = len(xs)
    return 0.0 if n == 0 else (xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0)
print("cold n=%d wall_med=%.1f queue_med=%.1f" % (len(cold), med([float(r[4]) for r in cold]), med([float(r[3]) for r in cold])))
if warm:
    print("warm n=%d wall_med=%.1f wall_max=%.1f queue_med=%.1f" % (len(warm), med([float(r[4]) for r in warm]), max(float(r[4]) for r in warm), med([float(r[3]) for r in warm])))
else:
    print("warm n=0")
print("light_admits=%d" % len(re.findall(r"light row admitted", log)))
PYEOF
  ;;
stop)
  pkill -f "[l]p-serve" 2>/dev/null; pkill -f "[s]erve.*--port $PORT" 2>/dev/null; sleep 4; echo stopped
  ;;
status)
  pgrep -f "[l]p-serve" >/dev/null && echo lp=alive || echo lp=down
  curl -s -m 3 http://127.0.0.1:$PORT/health -H "Authorization: Bearer $KEY" | head -c 160; echo
  ;;
esac
