#!/bin/bash
# r5p - the decode half of the format question, on the same lane: what does UD's decode ladder look
# like on cards 2,5? r5n settled prefill (fused NVFP4 784 vs UD 710 tok/s at 32K) and the C4
# aggregate, but the tg columns it printed have no UD reference beside them, and the whole point of
# switching a production lane to NVFP4 is that nothing else gets worse.
#
# One model, no NVFP4 flags at all, two lean ladder passes in one boot (drop the first): that is all
# this is. `LEGION_DEBUG_STEP_TIMING=0` and the same expert-profile copy as the NVFP4 arms, so the
# only difference from f_off/f_new is the checkpoint.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
PROFILE=/data/work/profiles/r5pair.bin
TIER=/data/cache/conv-tier-r5p
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
OUT=/data/work/legion/r5p
PORT=8099
mkdir -p "$OUT"
SUM=$OUT/summary.txt
: > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
xid() { dmesg 2>/dev/null | grep -c Xid; }
XID0=$(xid)
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LB_API_KEY:-${LEGION_API_KEY:-}}"')
unset LEGION_EXTRA LEGION_ARM
if env | grep -q '^LEGION_'; then say "FATAL LEGION_* still in the harness env"; exit 2; fi
export LB_URL="http://127.0.0.1:$PORT"
export LB_MODEL=qwen3.8-flash-next-test

cp lane.env lane.env.r5p_ud
{
  echo "# r5p_ud $(date -Is) dev-2card cards 2,5 UD decode parity"
  echo "export LEGION_MODEL=$UD"
  echo "export LEGION_BIN=/data/work/legion/bin-shapestat"
  echo "export LEGION_PORT=$PORT"
  echo "export LEGION_HOST_BIND=127.0.0.1"
  echo "export LEGION_DEBUG_STEP_TIMING=0"
  echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE\""
} >> lane.env.r5p_ud

say "r5p start xid0=$XID0"
LEGION_LANE_ENV=/data/work/legion/lane.env.r5p_ud "$LANE" 2 start > "$OUT/ud.boot" 2>&1 || {
  say "BOOT-FAIL"; tail -12 "$OUT/ud.boot" | sed 's/^/    /' | tee -a "$SUM"; exit 1; }
log=$(ls -t logs/legion-2-*.log | head -1)
pid=$(pgrep -f -- "serve.*--gpus 2( |\$)" | head -1)
say "argv model ok: $(tr '\0' ' ' < /proc/$pid/cmdline | grep -cF UD-Q4_K_XL)"
say "nvfp4 env (want none): [$(tr '\0' '\n' < /proc/$pid/environ | grep -E '^LEGION_NVFP4' | tr '\n' ' ')]"
for pass in 1 2; do
  RT_LADDER=lean timeout 1500 python3.11 eval/r5ktg.py > "$OUT/ud.tg$pass" 2>&1
  say "ladder pass$pass rc=$?"
  sed 's/^/    /' "$OUT/ud.tg$pass" | tee -a "$SUM"
done
say "end-state alive=$(curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && echo yes || echo NO) xid=$(xid) err=$(grep -icE 'invalid argument|cuMemCreate|out of memory|cudaError|panicked' "$log" || true)"
"$LANE" 2 stop > /dev/null 2>&1
say "r5p done xid_final=$(xid)"
