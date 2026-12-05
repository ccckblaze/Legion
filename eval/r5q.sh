#!/bin/bash
# r5q - put r5p's short-row tax on a token axis, and take the flags out of the explanation.
#
# r5p left two things unresolved. (1) Its UD arm ran the lane's plain argv while the NVFP4 arms
# carried `--prefill-keep-cache 0 --prefill-staging-reuse true`, so part of the 21 % tg gap could
# belong to the argv instead of the checkpoint. (2) The gap was measured at 2.9K and 11.5K only,
# while the wins were measured at 32K and 100K, so "NVFP4 is a deep-window format" was a shape
# story with two points on it, not a curve.
#
# Three arms, two boots each, alternating so host drift hits every arm twice:
#   nvf  bin-fold  NVFP4  CACHE=1 STAGE=1 FUSED=1   + the staging argv        (the adoption arm)
#   ud   bin-fold  UD                               + the same staging argv   (matched control)
#   udn  bin-fold  UD                               no staging argv           (prices the argv)
# `bin-fold` for all three: the fold touches NVFP4's Piece only, so one binary removes the r5n/r5p
# binary difference from the decode comparison. Fixture: RT_LADDER=cross - one row at 2.9K, 11.5K,
# 28K, 46K, 90K prompt tokens, which is the axis the decision is actually made on.
#
# Protocol: two passes per boot, drop the first, median of what remains; boot drift is 5-10 % and a
# single pass has already been seen to move a UD aggregate by 21 % (r5p pass 1 against pass 2).
# Production stays up on 0,1,3,4 and is only recorded, never touched; the dev lane is cards 2,5.
set -uo pipefail

cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=/data/work/legion/bin-fold
PROFILE=/data/work/profiles/r5pair.bin
TIER=/data/cache/conv-tier-r5q
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
NVF=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
OUT=/data/work/legion/r5q
PORT=8099
STAGE_ARGV="--prefill-keep-cache 0 --prefill-staging-reuse true"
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

prodload() {
  local lg cut
  lg=$(ls -t /data/work/legion/logs/legion-4-*.log 2>/dev/null | head -1)
  [ -n "$lg" ] || { echo "prod:none"; return; }
  cut=$(date -u -d '-5 minutes' +%Y-%m-%dT%H:%M:%S)
  echo "prod_req_5min=$(awk -v c="$cut" '/request done/ && substr($0,1,19) >= c {n++} END {print n+0}' "$lg" 2>/dev/null)"
}

mkarm() {  # mkarm <name> <model> <env-exports> <extra argv>
  local arm=$1 model=$2 envx=$3 flagx=$4
  cp lane.env "lane.env.r5q_$arm"
  {
    echo "# r5q_$arm $(date -Is) dev-2card cards 2,5 $(basename "$BIN") $model"
    echo "export LEGION_MODEL=$model"
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_DEBUG_STEP_TIMING=0"
    [ -n "$envx" ] && printf '%s\n' "$envx"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE --prefill-chunk 4096 $flagx\""
  } >> "lane.env.r5q_$arm"
}

alive() { curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; }
errcount() { grep -icE "invalid argument|cuMemCreate|out of memory|cudaError|error 700|panicked" "$1" 2>/dev/null || true; }

runboot() {  # runboot <arm> <boot-no>
  local arm=$1 boot=$2 log pid rc p fused
  case $arm in
    nvf) mkarm nvf "$NVF" "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1
export LEGION_NVFP4_FUSED=1" "$STAGE_ARGV" ;;
    ud)  mkarm ud  "$UD"  "" "$STAGE_ARGV" ;;
    udn) mkarm udn "$UD"  "" "" ;;
    *) say "FATAL unknown arm $arm"; return 2 ;;
  esac
  say "== $arm boot$boot begin $(prodload) xid=$XID0"
  LEGION_LANE_ENV="/data/work/legion/lane.env.r5q_$arm" "$LANE" 2 start > "$OUT/$arm.b$boot.boot" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then say "  BOOT-FAIL rc=$rc"; tail -10 "$OUT/$arm.b$boot.boot" | sed 's/^/    /' | tee -a "$SUM"; return 1; fi
  log=$(ls -t logs/legion-2-*.log | head -1)
  pid=$(pgrep -f -- "serve.*--gpus 2( |\$)" | head -1)
  say "  model=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -oE '(UD-Q4_K_XL|NVFP4)' | head -1) nvfp4env=[$(tr '\0' '\n' < /proc/$pid/environ | grep -E '^LEGION_NVFP4' | sort | tr '\n' ' ')] argv_stage=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -c prefill-keep-cache)"
  fused=$(grep -c "expert fused: a scaled" "$log" 2>/dev/null || true); fused=${fused:-0}
  if [ "$arm" = nvf ]; then
    [ "$fused" -ge 1 ] && say "  fused-line OK (count=$fused)" || say "  FUSED-LINE MISSING - this nvf boot measured mul_mat_id"
  else
    [ "$fused" = 0 ] && say "  fused-line absent, as a UD boot wants" || say "  FUSED-LINE on a UD boot ($fused) - arm set wrong"
  fi
  for p in 1 2; do
    RT_LADDER=cross timeout 2400 python3.11 eval/r5ktg.py > "$OUT/$arm.b$boot.p$p" 2>&1
    rc=$?
    say "  cross pass$p rc=$rc"
    sed 's/^/    /' "$OUT/$arm.b$boot.p$p" | tee -a "$SUM"
    alive || { say "  PASS$p-DEAD engine stopped answering"; break; }
    sleep 20
  done
  say "  end-state alive=$(alive && echo yes || echo NO) xid=$(xid) err_lines=$(errcount "$log")"
  cp "$log" "$OUT/$arm.b$boot.log"
  "$LANE" 2 stop > /dev/null 2>&1
  say "== $arm boot$boot end"
}

say "r5q start port=$PORT xid0=$XID0 bin=$(cat /data/work/legion/bin-fold.sha 2>/dev/null)"
for boot in 1 2; do
  for arm in ${ARMS:-ud nvf udn}; do
    runboot "$arm" "$boot" || say "-- $arm boot$boot did not complete"
    sleep 15
  done
done
say "r5q done xid_final=$(xid) (start $XID0)"
