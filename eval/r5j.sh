#!/bin/bash
# r5j - replay LEGION_NVFP4_STAGE=1 on the dev lane (cards 2,5) after the Xid-31 storm.
#
# Why: docs/ac922-nvfp4-residency.md Phase-3 left the STAGE=1 verdict hanging on a poisoned
# lane - R1 passed 446/440 tok/s at 09:18 and the SAME binary died at 11:20, after R2's rogue
# ampere-geometry kernel did OOB writes on GPU2 (first of eight Xid 31 on 0004:06:00). Since
# then every STAGE=1 boot faults at the first step reading the staged VMM range. The box has
# not been rebooted (uptime -s 2026-11-27). This arm set decides which of two worlds we are in:
#   staged lands ~3x streamed again  -> the lane healed, STAGE=1 is a live lever, quality chain next
#   staged faults with a new Xid 31  -> the lane is still poisoned, a group reset (production
#                                       pause) is the prerequisite, STAGE stays parked
#
# Shape: one binary (bin-shapestat, 7b663f7b - carries both NVFP4 flags), one fixture, one
# machine state, production left running on cards 0,1,3,4 so the three arms see identical
# interference (this is a ratio measurement, and the r5h/r5h2 baseline of 269 tok/s for
# STAGE=0 was taken under the same load). Loopback bind + a port nobody was told about, so no
# foreign request can enter the boot.
#
# Prompts >=45 s apart: a second lend while a refill is in flight races (the race fix landed in
# feb6d2d but bin-shapestat predates it? no - it is 7b663f7b; spacing is belt and braces, and
# reuse=false fails soft rather than crashing).
set -uo pipefail

cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=/data/work/legion/bin-shapestat
PROFILE=/data/work/profiles/r5pair.bin
TIER=/data/cache/conv-tier-r5j
NVF=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
OUT=/data/work/legion/r5j
PORT=8099
PROMPT=${PROMPT:-32768}
mkdir -p "$OUT"
SUM=$OUT/summary.txt
: > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }

# lane.env carries the key - and LEGION_EXTRA.  Sourcing it here exported the PRODUCTION
# `LEGION_EXTRA` into this harness, and the lane composes `EXTRA = $LEGION_EXTRA
# $INHERITED_EXTRA $ARM`, i.e. the inherited production flags land AFTER the arm delta: every
# arm booted with production's conv-disk tier and was (correctly) refused by the tier guard
# (r5j rev1, 2026-12-05 09:10).  Take only the key, in a subshell, and never print it.
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LB_API_KEY:-${LEGION_API_KEY:-}}"')
unset LEGION_EXTRA LEGION_ARM
if env | grep -q '^LEGION_'; then say "FATAL LEGION_* still in the harness env"; exit 2; fi
export LB_URL="http://127.0.0.1:$PORT"
export LB_MODEL=qwen3.8-flash-next-test

xid() { dmesg 2>/dev/null | grep -c Xid; }
XID0=$(xid)
prodload() {   # how busy production was, so the summary carries its own interference note
  local lg; lg=$(ls -t /data/work/legion/logs/legion-4-*.log 2>/dev/null | head -1)
  [ -n "$lg" ] || { echo "prod:none"; return; }
  echo "prod_req_5min=$(awk -v t="$(date -d '-5 minutes' +%s)" '
    /request done/ { if (match($0, /timestamp=[0-9]+/)) { ts=substr($0,RSTART+10,RLENGTH-10)+0; if (ts>=t) c++ } }
    END { print c+0 }' "$lg" 2>/dev/null)"
}

# mkarm <name> <model-gguf> "<extra env exports, newline separated>" "<extra argv flags>"
# The NVFP4 levers are ENVIRONMENT, not argv (src/residency/experts.rs:66 reads
# LEGION_NVFP4_STAGE straight from env). rev2 of this harness wrote the arm block without
# LEGION_NVFP4_CACHE at all, so its "nvf_s0" booted the uncached path - visible at once in
# `expert cache layers=1 slots=512` (a cached NVFP4 stack claims layers=49) and in an empty
# `environ nvfp4:` line. Hence: assert the environ per arm, below.
mkarm() {
  local arm=$1 model=$2 envx=$3 flagx=$4
  cp lane.env "lane.env.r5j_$arm"
  {
    echo "# r5j_$arm $(date -Is) dev-2card cards 2,5 bin-shapestat"
    echo "export LEGION_MODEL=$model"
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_DEBUG_STEP_TIMING=3"
    [ -n "$envx" ] && printf '%s\n' "$envx"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE --prefill-chunk 4096 $flagx\""
  } >> "lane.env.r5j_$arm"
}

# What each arm's engine environment MUST contain, and what its cache line must show.
want_env() {
  case "$1" in
    nvf_c0) echo "" ;;
    nvf_s0) echo "LEGION_NVFP4_CACHE=1" ;;
    nvf_s1) echo "LEGION_NVFP4_CACHE=1 LEGION_NVFP4_STAGE=1" ;;
    ud)     echo "" ;;
  esac
}

runarm() {  # runarm <name>
  local arm=$1 log pid rc
  say "== arm $arm begin  $(prodload) xid=$XID0"
  LEGION_LANE_ENV="/data/work/legion/lane.env.r5j_$arm" "$LANE" 2 start > "$OUT/$arm.boot" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then say "  BOOT-FAIL rc=$rc"; tail -12 "$OUT/$arm.boot" | sed 's/^/    /' | tee -a "$SUM"; return 1; fi
  log=$(ls -t logs/legion-2-*.log | head -1)
  pid=$(pgrep -f -- "serve.*--gpus 2( |\$)" | head -1)
  # Arm identity proof: the r5h2 rev died because a wave's arm delta was dropped and every arm
  # booted the production shape. Assert the model and the NVFP4 flags are really in the process.
  {
    echo "-- argv: $(tr '\0' ' ' < /proc/$pid/cmdline | tr -s ' ')"
    echo "-- environ nvfp4: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^LEGION_NVFP4' | sort | tr '\n' ' ')"
    echo "-- cache line: $(grep -m1 -E 'expert cache.*layers=' "$log" | tr -s ' ')"
  } >> "$OUT/$arm.identity"
  local want_model=$NVF; [ "$arm" = ud ] && want_model=$UD
  if tr '\0' ' ' < /proc/$pid/cmdline | grep -qF -- "$want_model"; then say "  argv-model OK"; else say "  argv-model MISMATCH"; fi
  local e want; want=$(want_env "$arm")
  for e in $want; do
    tr '\0' '\n' < /proc/$pid/environ | grep -qxF -- "$e" || say "  ENV-MISSING $e (arm would measure the wrong path)"
  done
  # A cached NVFP4 stack claims every expert layer (49); the uncached path claims ~1. This is
  # the fastest proof of which residency path the boot actually took.
  local layers; layers=$(sed -n 's/.*expert cache layers=\([0-9]*\).*/\1/p' "$log" | tail -1)
  say "  cache layers=$layers (want 49 for c0/s0/s1 with the pool on; nvf_c0 expects ~1)"
  [ -n "$layers" ] || say "  WARN no expert-cache line at all"

  local pass
  for pass in 1 2; do
    say "  pass$pass cold ${PROMPT} prefill start"
    PS_REPS=1 PS_CHUNK=4096 timeout 1800 python3.11 eval/prefillsteps.py "$PROMPT" > "$OUT/$arm.p$pass.out" 2>&1
    rc=$?
    local tp rate
    tp=$(grep -oE 'tok/s[^|]*' "$OUT/$arm.p$pass.out" | head -1)
    rate=$(grep -E "^ *$PROMPT|$PROMPT " "$OUT/$arm.p$pass.out" | tail -2 | tr '\n' ' ')
    say "  pass$pass rc=$rc  $rate"
    if ! curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; then
      say "  PASS$pass-DEAD engine stopped answering"
      tail -20 "$log" | sed 's/^/    /' | tee -a "$SUM"
      say "  xid now=$(xid) (was $XID0)"
      dmesg -T 2>/dev/null | grep -i xid | tail -3 | sed 's/^/    /' | tee -a "$SUM"
      "$LANE" 2 stop > /dev/null 2>&1
      return 1
    fi
    say "  pass$pass alive; xid=$(xid); $(prodload)"
    [ $pass -lt 2 ] && sleep 45
  done
  RS_URL="http://127.0.0.1:$PORT/v1/stats" python3.11 r5i.py >> "$OUT/$arm.stats" 2>&1
  cp "$log" "$OUT/$arm.log"
  "$LANE" 2 stop > /dev/null 2>&1
  say "== arm $arm end"
  return 0
}

# Four arms, one binary, one fixture: c0 prices the scaled cache itself, s0 is the streamed
# baseline r5h/r5h2 measured (269 tok/s at 32K), s1 is the question (doc: 3.1x on 4 cards),
# ud is the reference the same machine gives at this shape.
say "r5j start  bin=$(basename "$BIN") prompt=$PROMPT cards=2,5 port=$PORT xid0=$XID0"
mkarm nvf_c0 "$NVF" "" ""
mkarm nvf_s0 "$NVF" "export LEGION_NVFP4_CACHE=1" ""
mkarm nvf_s1 "$NVF" "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1" "--prefill-keep-cache 0 --prefill-staging-reuse false"
mkarm ud     "$UD" "" ""

for a in nvf_c0 nvf_s0 nvf_s1 ud; do
  runarm "$a" || say "-- $a did not complete"
  sleep 20
done

say "== byte account (bytework.py)"
python3.11 bytework.py "$OUT"/nvf_c0.log "$OUT"/nvf_s0.log "$OUT"/nvf_s1.log "$OUT"/ud.log >> "$SUM" 2>&1
say "== per-arm stats"
for a in nvf_s0 nvf_s1 ud; do [ -r "$OUT/$a.stats" ] && say "  $a $(tail -1 "$OUT/$a.stats")"; done
say "r5j done xid_final=$(xid) (start $XID0)"
