#!/bin/bash
# r5o - the quality chain for LEGION_NVFP4_FUSED=1: does the fused arm change what the model says?
#
# r5n made the fused arm a ~2x aggregate lever, which makes it an adoption candidate, and it is a
# non-bitwise change of the arithmetic path (same bytes, same products, accumulation shaped by the op
# instead of by mul_mat_id). The chain here is the one the repo already uses for a non-bitwise flag:
# det x2 with the sha compared ACROSS arms (within an arm det is trivially true and proves nothing
# about the flag), the accuracy battery, and the deep-window needle.
#
#   q_off  bin-shapestat  staged, mul_mat_id          the baseline's shas
#   q_new  bin-fold       staged, fused + the fold    compared against them
#
# Equal shas with equal accuracy: adopt on r5n's numbers. Different shas: adoption rests on accuracy
# and the needle only - the fold itself is separately proven bit-neutral, so anything that moves here
# moves because of the op, not the fold.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OLD=/data/work/legion/bin-shapestat
NEW=/data/work/legion/bin-fold
PROFILE=/data/work/profiles/r5pair.bin
TIER=/data/cache/conv-tier-r5o
NVF=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
OUT=/data/work/legion/r5o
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
export AB_MODEL=qwen3.8-flash-next-test

mkarm() {  # mkarm <name> <bin> "<env exports>"
  local arm=$1 bin=$2 envx=$3
  cp lane.env "lane.env.r5o_$arm"
  {
    echo "# r5o_$arm $(date -Is) dev-2card cards 2,5 $(basename "$bin")"
    echo "export LEGION_MODEL=$NVF"
    echo "export LEGION_BIN=$bin"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_DEBUG_STEP_TIMING=0"
    [ -n "$envx" ] && printf '%s\n' "$envx"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE --prefill-keep-cache 0 --prefill-staging-reuse true\""
  } >> "lane.env.r5o_$arm"
}
alive() { curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; }
errcount() { grep -icE "invalid argument|cuMemCreate|out of memory|cudaError|error 700|panicked" "$1" 2>/dev/null || true; }

runarm() {  # runarm <name> <bin> <env exports>
  local arm=$1 bin=$2 envx=$3 log pid rc
  say "== arm $arm begin bin=$(basename "$bin") xid=$XID0"
  LEGION_LANE_ENV="/data/work/legion/lane.env.r5o_$arm" "$LANE" 2 start > "$OUT/$arm.boot" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then say "  BOOT-FAIL rc=$rc"; tail -10 "$OUT/$arm.boot" | sed 's/^/    /' | tee -a "$SUM"; return 1; fi
  log=$(ls -t logs/legion-2-*.log | head -1)
  pid=$(pgrep -f -- "serve.*--gpus 2( |\$)" | head -1)
  say "  environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^LEGION_NVFP4' | sort | tr '\n' ' ')"
  say "  cache layers=$(sed -n 's/.*expert cache layers=\([0-9]*\).*/\1/p' "$log" | tail -1)"
  say "  fused lines=$(grep -c 'expert fused: a scaled' "$log" 2>/dev/null || true) (only $(basename "$bin") can print one)"

  timeout 2400 python3.11 eval/qualLegion.py det > "$OUT/$arm.det" 2>&1
  say "  det rc=$?  $(cat "$OUT/$arm.det")"
  timeout 2400 python3.11 eval/qualLegion.py needle > "$OUT/$arm.needle" 2>&1
  say "  needle rc=$?  $(cat "$OUT/$arm.needle")"
  say "  end-state alive=$(alive && echo yes || echo NO) xid=$(xid) err_lines=$(errcount "$log")"
  cp "$log" "$OUT/$arm.log"
  "$LANE" 2 stop > /dev/null 2>&1
  say "== arm $arm end"
}

say "r5o start port=$PORT xid0=$XID0"
mkarm q_off "$OLD" "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1"
mkarm q_new "$NEW" "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1
export LEGION_NVFP4_FUSED=1"
for a in q_off q_new; do
  case $a in q_new) b=$NEW; e="export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1
export LEGION_NVFP4_FUSED=1" ;; *) b=$OLD; e="export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1" ;; esac
  runarm "$a" "$b" "$e" || say "-- $a did not complete"
  sleep 15
done
say "r5o done xid_final=$(xid) (start $XID0)"
say "compare: q_off shas vs q_new shas (equal = the op changed nothing a caller can see)"
