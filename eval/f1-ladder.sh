#!/bin/bash
# F1 verification on 2 cards: boot the re-built binary with the lend domain back ON
# (STAGE=1 + audit level 1) and run eval/lend-ladder.sh against it. Pre-F1, every boot died
# between the 9.5K and 35K cuts (docs/ac922-q4-loop-adapter.md §27); F1 must show
# `expert cache lent` at every step, 0 audit hits, health 200 to the last cut.
# Timing slot: after pa-train releases cards 2/5 (~21:30) and before the 22:15 night batch.
set -uo pipefail
cd /data/work/legion || exit 2
BIN=${F1_BIN:-/data/work/legion/bin-ws.f1}
[ -x "$BIN" ] || { echo "NO-BIN $BIN"; exit 3; }
export WPROD_CARDS=2
KEY=$(bash -c "source lane.env >/dev/null 2>&1; printf %s \"\${LEGION_API_KEY}\"")
rm -rf /data/cache/conv-tier-f1; mkdir -p /data/cache/conv-tier-f1
echo "F1-LADDER start $(date +%H:%M:%S) bin=$(sha256sum "$BIN" | cut -c1-12)"
if ! bash eval/wprod.sh bench "$BIN" 8097 \
    ENV:LEGION_MODEL_DIR=/data/models/LLM \
    ENV:LEGION_MODEL=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf \
    ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1 \
    ENV:LEGION_LEND_AUDIT=1 \
    ENV:LEGION_CTX=131072 \
    --conv-disk /data/cache/conv-tier-f1 --resident-window-budget 131072 \
    > f5/f1-boot.out 2>&1; then
  echo BOOT-FAIL; tail -20 f5/f1-boot.out; exit 4
fi
L=$(ls -t logs/legion-2-*.log | head -1)
echo "up log=$(basename $L)"
grep -aE "expert fused|expert cache layers" "$L" | tail -2 | cut -c1-140
# lend-ladder.sh hard-codes K/U for the loop lane; export what needle2 reads instead
export NU_URL=http://127.0.0.1:8097 NU_KEY="$KEY" NU_MODEL=qwen3.8-flash-next-test
for cut in 150 470 940 2000 3500; do
  T0=$(grep -c "" "$L")
  NU_CUT=$cut NU_MT=8 timeout 900 python3.11 f5/needle2.py > /tmp/f1ll.$cut.json 2>&1
  RC=$?
  SEG=$(sed -n "$((T0+1)),\$p" "$L")
  LENT=$(echo "$SEG" | grep -c "expert cache lent")
  AUD=$(echo "$SEG" | grep -c "lend audit.*hits\|audit hit")
  BAD=$(echo "$SEG" | grep -c "CUDA error\|panicked")
  ALIVE=$(curl -s -m 3 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $KEY" $NU_URL/health)
  echo "cut=$cut rc=$RC lend=$LENT auditwarn=$AUD cudaerr=$BAD health=$ALIVE"
  [ "$ALIVE" != "200" ] && { echo "F1-LADDER-DEAD at cut=$cut"; break; }
done
grep -a "lend audit" "$L" | tail -4 | cut -c1-180
./legion-lane.sh 2 stop >/dev/null 2>&1
echo "F1-LADDER-END $(date +%H:%M:%S)"
