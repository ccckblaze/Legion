#!/bin/bash
# Fires prompts of growing depth at one boot; after each, records (a) whether the engine
# self-reported an expert-cache lend, (b) whether it is still alive. The first size where the
# log shows a lend and the process dies is the minimal repro for §25.
L=$1; K="${LEND_LANE_KEY:?the 8097 dev lane key - pass it in the environment, never commit it}"; U=http://127.0.0.1:8097
B0=$(grep -c "" $L)
for cut in 150 470 940 2000 3500; do
  T0=$(grep -c "" $L)
  NU_MODEL=qwen3.8-flash-next NU_CUT=$cut NU_MT=8 timeout 900 python3 /data/work/legion/f5/needle2.py > /tmp/ll.$cut.json 2>&1
  RC=$?
  SEG=$(sed -n "$((T0+1)),\$p" $L)
  LENT=$(echo "$SEG" | grep -c "expert cache lent")
  BAD=$(echo "$SEG" | grep -c "CUDA error\|panicked")
  ALIVE=$(curl -s -m 3 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $K" $U/health)
  TOK=$(grep -o "\"approx_tokens\": [0-9]*" /tmp/ll.$cut.json | head -1 | tr -d " ")
  echo "cut=$cut $TOK rc=$RC lend=$LENT cudaerr=$BAD health=$ALIVE"
  [ "$ALIVE" != "200" ] && { echo "DEAD at cut=$cut"; break; }
done
