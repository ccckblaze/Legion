#!/bin/bash
# r5k - is `LEGION_NVFP4_STAGE=1` safe against real traffic, and what does it cost decode?
#
# r5j settled the speed question on the dev lane (32K cold prefill, cards 2,5, one binary):
#   uncached 268 tok/s | cache 293 | cache+staged 384   (UD reference ~625)
# with `pre_exp_host_gb=0` on the staged arm's prompt steps, i.e. the prompt stopped reading
# experts from the host. What r5j did NOT test, because it spaced its prompts 45 s apart:
#
#   1. decode. Staging lends expert slots to prompts; if that costs tg or the concurrent ladder,
#      adoption has to pay for it. `tgbase.py` runs s2k x1, s8k x4, d65k x1, d65k x4 and prints
#      the engine's own pp/tg plus agg rows/s.
#   2. the refill race. The doc's crash was `cudaMemcpy: invalid argument` on a lend ~3 s after a
#      restore's refill with reuse `true`, and `cuMemCreate` OOM with reuse `false`. feb6d2d1
#      defers a step instead, and bin-shapestat (7b663f7b) contains it. This harness tries to hit
#      the window anyway: N cold deep prompts concurrently, each followed immediately by a revive
#      of its own prefix (r5race.py). reuse `false` first because it fails soft, then the default
#      `true` because that is the config adoption would actually run.
#
# Verdicts this can return: staged is safe and decode-neutral (go to the quality chain and the
# 4-card paired A/B), staged costs decode (record the price), staged races (the deferral is not
# enough - STAGE stays off production until the serialization lands).
set -uo pipefail

cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=/data/work/legion/bin-shapestat
PROFILE=/data/work/profiles/r5pair.bin
TIER=/data/cache/conv-tier-r5k
NVF=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
OUT=/data/work/legion/r5k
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

mkarm() {  # mkarm <name> "<env exports>" "<extra argv flags>"
  local arm=$1 envx=$2 flagx=$3
  cp lane.env "lane.env.r5k_$arm"
  {
    echo "# r5k_$arm $(date -Is) dev-2card cards 2,5 bin-shapestat"
    echo "export LEGION_MODEL=$NVF"
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_DEBUG_STEP_TIMING=0"
    [ -n "$envx" ] && printf '%s\n' "$envx"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE $flagx\""
  } >> "lane.env.r5k_$arm"
}

alive() { curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; }

# The strings the doc says the race prints. A clean run must contain none of them.
scan() {  # scan <log> -> prints hits, empty when clean
  grep -icE "invalid argument|cuMemCreate|out of memory|cudaError|error 700|panicked" "$1" 2>/dev/null || true
}

runarm() {  # runarm <name> <tg|norace?>  (tg=1 to run the decode ladder first)
  local arm=$1 wanttg=$2 log pid rc
  say "== arm $arm begin xid=$XID0"
  LEGION_LANE_ENV="/data/work/legion/lane.env.r5k_$arm" "$LANE" 2 start > "$OUT/$arm.boot" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then say "  BOOT-FAIL rc=$rc"; tail -10 "$OUT/$arm.boot" | sed 's/^/    /' | tee -a "$SUM"; return 1; fi
  log=$(ls -t logs/legion-2-*.log | head -1)
  pid=$(pgrep -f -- "serve.*--gpus 2( |\$)" | head -1)
  say "  environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^LEGION_NVFP4' | sort | tr '\n' ' ')"
  say "  cache layers=$(sed -n 's/.*expert cache layers=\([0-9]*\).*/\1/p' "$log" | tail -1)"

  if [ "$wanttg" = 1 ]; then
    say "  decode ladder (tgbase.py)"
    timeout 2400 python3.11 eval/tgbase.py > "$OUT/$arm.tg" 2>&1
    say "  ladder rc=$?"
    sed 's/^/    /' "$OUT/$arm.tg" | tee -a "$SUM"
  fi

  say "  race: 3 cold 32K streams + revives, 2 s apart"
  RR_N=3 RR_TOKENS=32768 RR_GAP=2 timeout 1800 python3.11 r5race.py > "$OUT/$arm.race" 2>&1
  rc=$?
  sed 's/^/    /' "$OUT/$arm.race" | tee -a "$SUM"
  say "  race rc=$rc alive=$(alive && echo yes || echo NO) xid=$(xid) err_lines=$(scan "$log")"
  # A second ladder after the race: if the deferral left the cache in a worse place, decode shows it.
  if alive; then
    timeout 2400 python3.11 eval/tgbase.py > "$OUT/$arm.tg2" 2>&1
    say "  post-race ladder rc=$?"
    sed 's/^/    /' "$OUT/$arm.tg2" | tee -a "$SUM"
  fi
  cp "$log" "$OUT/$arm.log"
  "$LANE" 2 stop > /dev/null 2>&1
  say "== arm $arm end"
}

say "r5k start bin=$(basename "$BIN") port=$PORT xid0=$XID0"
mkarm nvf_s0  "export LEGION_NVFP4_CACHE=1" ""
mkarm nvf_s1f "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1" "--prefill-keep-cache 0 --prefill-staging-reuse false"
mkarm nvf_s1t "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1" "--prefill-keep-cache 0 --prefill-staging-reuse true"

for spec in "nvf_s0 1" "nvf_s1f 1" "nvf_s1t 0"; do
  # shellcheck disable=SC2086
  runarm $spec || say "-- $spec did not complete"
  sleep 20
done
say "r5k done xid_final=$(xid) (start $XID0)"
