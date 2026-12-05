#!/bin/bash
# f13 - the NVFP4 4-card production-shape A/B that R5q leaves owed (AC922 S69.9).
#
# R5n/R5o/R5p/R5q settled the mechanism on 2 cards: the NVFP4 deficit was a wiring gap (a scaled
# stack was turned away from the fused expert op), not sm_70. With CACHE/STAGE/FUSED the format wins
# prefill in 20 of 20 paired passes (+2.3 % to +13.8 %) and costs decode 10-15 % at chat rows, 3.5 %
# at 90K. Two arms are owed before a switch, and both need this lane: the 4-card shape (where the
# delivery argument is STRONGER than on 2 cards, so the format should look better, not worse), and
# the 4x full-window aggregate the deliverable quotes.
#
#   ud   the UD checkpoint, no LEGION_NVFP4_*                - the matched control
#   nvf  the NVFP4 checkpoint, CACHE=1 STAGE=1 FUSED=1       - the adoption arm
# Both carry the same staging argv (`--prefill-keep-cache 0 --prefill-staging-reuse true
# --prefill-chunk 4096`), the same pinned profile, and the SAME empty tier, so neither inherits the
# other's chains and every prefill in the fixture is cold-vs-cold. The fused line is asserted per
# boot: an nvf boot without it measured `mul_mat_id` and must be voided, not averaged.
#
# Fixtures per boot, in order: the `cross` ladder twice (single-row pp/tg by band), `fullwindow` n=4
# (the 4x full-window aggregate at the production shape, from the calibration cache so both arms run
# the same bytes), and `aggarm` at 131072 (the daily-depth C1/C2/C4).
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=${F13_BIN:-/data/work/legion/bin-ws.new}
PROFILE=/data/work/profiles/r5pair.bin
TIER=${F13_TIER:-/data/cache/conv-tier-f13}
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
NVF=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
OUT=/data/work/legion/f5; PORT=${F13_PORT:-8097}
SUM=$OUT/summary-f13.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export AGG_URL="$LB_URL"
export LB_MODEL=qwen3.8-flash-next-test; export AGG_MODEL=qwen3.8-flash-next-test
mkdir -p "$TIER/blocks" "$TIER/states"
xid() { dmesg 2>/dev/null | grep -c Xid; }
XID0=$(xid)
alive() { curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; }

mkarm() {  # mkarm <name> <model> <env-exports> <extra argv>
  local arm=$1 model=$2 envx=$3 flagx=$4
  cp lane.env "lane.env.f13_$arm"
  { echo "# f13_$arm $(date -Is) 4-card production shape $(basename "$BIN") $model"
    echo "export LEGION_MODEL=$model"
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    [ -n "$envx" ] && printf '%s\n' "$envx"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE $flagx\""
  } >> "lane.env.f13_$arm"
}

runboot() {  # runboot <arm> <boot>
  local arm=$1 boot=$2 log pid fused rc
  case $arm in
    nvf) mkarm nvf "$NVF" "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1
export LEGION_NVFP4_FUSED=1" "--prefill-keep-cache 0 --prefill-staging-reuse true --prefill-chunk 4096" ;;
    ud)  mkarm ud  "$UD"  "" "--prefill-keep-cache 0 --prefill-staging-reuse true --prefill-chunk 4096" ;;
    *) say "FATAL unknown arm $arm"; return 2 ;;
  esac
  say "== $arm boot$boot begin xid=$XID0"
  LEGION_LANE_ENV="/data/work/legion/lane.env.f13_$arm" "$LANE" 4 start > "$OUT/f13-$arm.b$boot.boot" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then say "  BOOT-FAIL rc=$rc"; tail -10 "$OUT/f13-$arm.b$boot.boot" | sed 's/^/   /' | tee -a "$SUM"; return 1; fi
  log=$(ls -t logs/legion-4-*.log | head -1); pid=$(pgrep -f "bin-.* serve" | head -1)
  say "  model=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -oE '(UD-Q4_K_XL|NVFP4)' | head -1) nvfp4env=[$(tr '\0' '\n' < /proc/$pid/environ | grep -E '^LEGION_NVFP4' | sort | tr '\n' ' ')] stage_argv=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -c prefill-keep-cache)"
  fused=$(grep -c "expert fused: a scaled" "$log" 2>/dev/null || true); fused=${fused:-0}
  if [ "$arm" = nvf ]; then
    [ "$fused" -ge 1 ] && say "  fused-line OK ($fused)" || say "  FUSED-LINE MISSING - void this boot (it measured mul_mat_id)"
  else
    [ "$fused" = 0 ] && say "  fused-line absent, as a UD boot wants" || say "  FUSED-LINE on a UD boot ($fused) - arm set wrong"
  fi
  grep -m1 -E "KV cache: a host tier|memory plan part=.context" "$log" | cut -c1-170 | sed 's/^/   /' | tee -a "$SUM"
  for p in 1 2; do
    RT_LADDER=cross timeout 1800 python3.11 eval/r5ktg.py > "$OUT/f13-$arm.b$boot.p$p" 2>&1
    say "  cross pass$p rc=$?"; grep -E "^(s2k_x1|c8k|c20k|c33k|c64k|LADDER|AGG)" "$OUT/f13-$arm.b$boot.p$p" | tail -8 | sed 's/^/   /' | tee -a "$SUM"
    alive || { say "  PASS$p-DEAD"; break; }
    sleep 15
  done
  timeout 1800 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/f13-$arm.b$boot-fw" 2>&1
  say "  fullwindow rc=$?"; grep -E "^warm|^RESULT|^FULLWINDOW" "$OUT/f13-$arm.b$boot-fw" | sed 's/^/   /' | tee -a "$SUM"
  timeout 1500 python3.11 eval/aggarm.py "f13-$arm-b$boot" 131072 ${F13_AGG_DOK:-240} > "$OUT/f13-$arm.b$boot.agg" 2>&1
  say "  aggarm rc=$?"; grep -E "^f13-$arm-b$boot C" "$OUT/f13-$arm.b$boot.agg" | sed 's/^/   /' | tee -a "$SUM"
  say "  end alive=$(alive && echo yes || echo NO) xid=$(xid) err=$(grep -acE ' WARN | ERROR ' "$log")"
  cp "$log" "$OUT/f13-$arm.b$boot.log"
  "$LANE" 4 stop > /dev/null 2>&1
  sleep 5
}
say "f13 start port=$PORT bin=$(basename "$BIN") sha=$(sha256sum "$BIN" 2>/dev/null | cut -c1-8) tier=$TIER"
for boot in ${F13_BOOTS:-1 2}; do
  for arm in ${F13_ARMS:-ud nvf}; do
    runboot "$arm" "$boot" || say "-- $arm boot$boot incomplete"
    sleep 10
  done
done
say "f13 done xid_final=$(xid)"
