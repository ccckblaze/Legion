#!/bin/bash
# r5n - is Legion's fused expert op worth anything on NVFP4, and is the folded E2M1 expansion
# worth anything inside it?  Three arms, one machine state, dev lane (cards 2,5).
#
#   f_off  bin-shapestat  CACHE=1 STAGE=1                  the mul_mat_id products (today's path)
#   f_old  bin-shapestat  CACHE=1 STAGE=1 FUSED=1          the fused op, per-code bit assembly
#   f_new  bin-fold       CACHE=1 STAGE=1 FUSED=1          the fused op, the QPN2 fold
#
# Why this shape: r5j put the remaining NVFP4 gap in the matmul (staged, NVFP4 moves fewer bytes
# per prompt token than UD and still takes 1.85x the wall), and r5h priced the fused arm only on
# the streamed tiers, where the read is host-side so an ALU change cannot show. With STAGE=1 the
# weights are in VRAM, which is the only place a cheaper dequant can pay.
#
# The fold is bit-neutral (tools/nvfp4_e2m1_fold_exact.rs: every code x every UE4M3 byte and every
# value of random blocks), so f_old vs f_new is a timing difference with no output difference to
# explain it. f_off is the arm r5h never got: since both binaries now print the fused line, an arm
# where `supported`-turned-the-scaled-stack-away says so instead of passing as a neutral result.
#
# Interference: production stays up on 0,1,3,4 (the dev lane is its own cards, but the host's
# memory bandwidth is shared, and NVFP4 reads make it sensitive). The race is not re-run here -
# r5k2 settled it. Prefill takes 3 passes, drop the first, median of the last two; boot drift is
# 5-10 %, so treat a single-digit per-arm delta as nothing.
set -uo pipefail

cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OLD=/data/work/legion/bin-shapestat
NEW=/data/work/legion/bin-fold
PROFILE=/data/work/profiles/r5pair.bin
TIER=/data/cache/conv-tier-r5n
NVF=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
OUT=/data/work/legion/r5n
PORT=8099
PROMPT=${PROMPT:-32768}
mkdir -p "$OUT"
SUM=$OUT/summary.txt
: > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
xid() { dmesg 2>/dev/null | grep -c Xid; }
XID0=$(xid)

# Only the key, from a subshell: sourcing lane.env here would export production's LEGION_EXTRA, and
# the lane composes "EXTRA = $LEGION_EXTRA $INHERITED_EXTRA $ARM", so production's flags would land
# after the arm delta and win.
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LB_API_KEY:-${LEGION_API_KEY:-}}"')
unset LEGION_EXTRA LEGION_ARM
if env | grep -q '^LEGION_'; then say "FATAL LEGION_* still in the harness env"; exit 2; fi
export LB_URL="http://127.0.0.1:$PORT"
export LB_MODEL=qwen3.8-flash-next-test

prodload() {  # how busy production was over the last 5 min (the log's own UTC prefix, no field needed)
  local lg cut
  lg=$(ls -t /data/work/legion/logs/legion-4-*.log 2>/dev/null | head -1)
  [ -n "$lg" ] || { echo "prod:none"; return; }
  cut=$(date -u -d '-5 minutes' +%Y-%m-%dT%H:%M:%S)
  echo "prod_req_5min=$(awk -v c="$cut" '/request done/ && substr($0,1,19) >= c {n++} END {print n+0}' "$lg" 2>/dev/null)"
}

mkarm() {  # mkarm <name> <bin> "<env exports>" "<extra argv flags>"
  local arm=$1 bin=$2 envx=$3 flagx=$4
  cp lane.env "lane.env.r5n_$arm"
  {
    echo "# r5n_$arm $(date -Is) dev-2card cards 2,5 $(basename "$bin")"
    echo "export LEGION_MODEL=$NVF"
    echo "export LEGION_BIN=$bin"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_DEBUG_STEP_TIMING=0"
    [ -n "$envx" ] && printf '%s\n' "$envx"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE --prefill-chunk 4096 $flagx\""
  } >> "lane.env.r5n_$arm"
}

alive() { curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; }
errcount() { grep -icE "invalid argument|cuMemCreate|out of memory|cudaError|error 700|panicked" "$1" 2>/dev/null || true; }

# The arm's identity as a number: how many times the fused line has to appear (an arm that does not
# use the op must not print it either, or the line is not a proof of anything). The line exists only
# on `bin-fold` (f304440), so an old-binary arm cannot prove itself - f_old is trusted through f_new
# instead: same gate code, same env, same flags, and r5n's f_off vs f_old difference is far too
# large for the arm not to have changed path.
want_fused() { case "$1" in f_new) echo 1 ;; *) echo 0 ;; esac; }

runarm() {  # runarm <name>
  local arm=$1 bin=$2 log pid rc layers fused
  say "== arm $arm begin bin=$(basename "$bin") $(prodload) xid=$XID0"
  LEGION_LANE_ENV="/data/work/legion/lane.env.r5n_$arm" "$LANE" 2 start > "$OUT/$arm.boot" 2>&1
  rc=$?
  if [ $rc -ne 0 ]; then say "  BOOT-FAIL rc=$rc"; tail -10 "$OUT/$arm.boot" | sed 's/^/    /' | tee -a "$SUM"; return 1; fi
  log=$(ls -t logs/legion-2-*.log | head -1)
  pid=$(pgrep -f -- "serve.*--gpus 2( |\$)" | head -1)
  say "  environ: $(tr '\0' '\n' < /proc/$pid/environ | grep -E '^LEGION_NVFP4' | sort | tr '\n' ' ')"
  layers=$(sed -n 's/.*expert cache layers=\([0-9]*\).*/\1/p' "$log" | tail -1)
  say "  cache layers=$layers (want 49)"
  # The arm's identity: the fused line appears only when a scaled stack really reached the op.
  fused=$(grep -c "expert fused: a scaled" "$log" 2>/dev/null || true)
  fused=${fused:-0}
  if [ "$(want_fused "$arm")" = 0 ]; then
    [ "$fused" = 0 ] && say "  fused-line absent, as this arm wants" || say "  FUSED-LINE PRESENT on the control arm ($fused) - the arm set is wrong"
  else
    [ "$fused" -ge 1 ] && say "  fused-line OK (count=$fused)" || say "  FUSED-LINE MISSING - supported() turned the scaled stack away, this arm measured mul_mat_id"
  fi

  local p rate
  for p in 1 2 3; do
    PS_REPS=1 PS_CHUNK=4096 timeout 1800 python3.11 eval/prefillsteps.py "$PROMPT" > "$OUT/$arm.p$p.out" 2>&1
    rc=$?
    rate=$(sed -n 's/.*wall= *\([0-9.]*\) s.*tok\/s= *\([0-9.]*\).*/wall=\1 tok\/s=\2/p' "$OUT/$arm.p$p.out" | tail -1)
    say "  prefill pass$p rc=$rc  $rate"
    alive || { say "  PASS$p-DEAD engine stopped answering"; break; }
    sleep 20
  done

  RT_LADDER=lean timeout 1500 python3.11 eval/r5ktg.py > "$OUT/$arm.tg" 2>&1
  say "  ladder rc=$?"
  sed 's/^/    /' "$OUT/$arm.tg" | tee -a "$SUM"
  say "  end-state alive=$(alive && echo yes || echo NO) xid=$(xid) err_lines=$(errcount "$log")"
  cp "$log" "$OUT/$arm.log"
  "$LANE" 2 stop > /dev/null 2>&1
  say "== arm $arm end"
}

say "r5n start port=$PORT xid0=$XID0 old=$(cat /data/work/legion/bin-shapestat.sha) new=$(cat /data/work/legion/bin-fold.sha)"
mkarm f_off "$OLD" "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1" "--prefill-keep-cache 0 --prefill-staging-reuse true"
mkarm f_old "$OLD" "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1
export LEGION_NVFP4_FUSED=1" "--prefill-keep-cache 0 --prefill-staging-reuse true"
mkarm f_new "$NEW" "export LEGION_NVFP4_CACHE=1
export LEGION_NVFP4_STAGE=1
export LEGION_NVFP4_FUSED=1" "--prefill-keep-cache 0 --prefill-staging-reuse true"

ARMS=${ARMS:-f_off f_old f_new}
for a in $ARMS; do
  case $a in f_new) b=$NEW ;; *) b=$OLD ;; esac
  runarm "$a" "$b" || say "-- $a did not complete"
  sleep 15
done
say "r5n done xid_final=$(xid) (start $XID0)"
