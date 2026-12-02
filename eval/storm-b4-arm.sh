#!/bin/bash
# AC922 #459.37: the four questions batch 3 could not answer, priced one boot each.
#
# What batch 3 settled (docs/ac922-decode-window-anatomy.md 26.9-26.10 and this script's own run):
# the shape flags were all no-ops or losses, an interleaved decode round costs 31 ms at one row and
# about 25 ms more per row (so the interleave arm spent its wall and lost 19% of the aggregate), and
# the two sockets carry the storm's DRAM reads exactly equally (nest: s0 ~ s8 at every sample), so
# NUMA placement is not the leak. What is left is the one unknown in the tg equation - the busy
# fraction d - the step's fixed part on Volta, and whether the OS places better than --numa auto.
set -u
SRC=${SRC:-/data/work/legion-src-tier}
FW=$SRC/eval/fw-ladder.sh
BIN=${BIN:-/data/work/legion/bin-ilv2}
WIN=${WIN:-131000}
GEN=${GEN:-2048}
N=${N:-8}
BASE_SEED=${BASE_SEED:-20261202}
# One profile per arm: --expert-profile saves the routing it saw back to the file ON EXIT
# (cli/serve.rs:315), so arms that share one path inherit each other's learned heat. Seeded from
# the production file, copied per arm, so a batch reads one starting point and no leak.
SEED=${SEED:-/data/work/expert-profile-legion.bin}
ENV_BASE=${ENV_BASE:-RUST_LOG=info,legion::engine::lm::host_time=debug}
MON=${MON:-$SRC/eval/nest-sample.sh}
# Timing off: batch 3 showed LEGION_DEBUG_STEP_TIMING=2 costs wall on its own (#459.31), and these
# arms are read for their absolute aggregate.
TIMING=${TIMING:-0}

run() { # name extra-flags extra-env
  local arm=$1 extra=$2 armenv=$3
  if [ -n "${SI_ONLY:-}" ] && ! echo " $SI_ONLY " | grep -q " $arm "; then
    echo "[$(date -Iseconds)] skip $arm (not in SI_ONLY)"; return 0
  fi
  local tier=/data/cache/conv-tier-$(echo "$arm" | tr -cd 'a-z0-9' | tr 'A-Z' 'a-z')
  local prof=/data/work/legion/profile-$(echo "$arm" | tr -cd 'a-z0-9' | tr 'A-Z' 'a-z').bin
  rm -rf "$tier"; mkdir -p "$tier"
  cp -f "$SEED" "$prof" || { echo "[$(date -Iseconds)] ABORT no seed profile"; return 1; }
  echo "[$(date -Iseconds)] === $arm extra='$extra $armenv' prof=$prof ==="
  [ -x "$MON" ] && bash "$MON" start "/data/work/legion/$arm.nest" >/dev/null 2>&1
  LD_ARM="$arm" LD_CARDS=4 LD_PORT=8099 LD_BIN="$BIN" LD_TIER="$tier" \
    LD_WIN="$WIN" LD_GEN="$GEN" LD_SEQ="$N" \
    LD_EXTRA="$extra --expert-profile $prof" LD_TIMING="$TIMING" \
    LD_ENV="$ENV_BASE $armenv" CS_SEED="$BASE_SEED" bash "$FW" < /dev/null 2>&1 | tail -3
  [ -x "$MON" ] && bash "$MON" stop >/dev/null 2>&1
  local log=/data/work/legion/$arm.log
  [ -f "$log" ] && echo "SHAPE $arm $(python3 "$SRC/eval/revivehit.py" "$log")"
}

# 1. d, the only unknown left in tg = BW / bytes-per-round. --hw-counters samples NVML (SM and
#    memory busy time, NVLink bytes, PCIe) from a background thread that runs nothing on the GPUs
#    (cli/serve.rs:1998), so this arm's /metrics is the anatomy's missing half: if the memory busy
#    time is ~100% the storm is at the DRAM/link roof and only bytes-per-round can move tg; if it
#    is ~30% the rounds are waiting and the fix is overlap. V100 has no GPM, so this is the only
#    hardware view of it we have.
run "B4-ctr" "--hw-counters --hw-counters-interval-ms 200" ""

# 2. The Volta state move. The Legion decode kernel is the default only on 9.0+ (gdn.rs: gpu_takes),
#    where it was measured; on sm_70 we pay ggml's 4-byte state loads. Same bits (#836), so a win
#    needs no quality gate beyond the det spot check and gdn/tests.rs.
run "B4-gdn" "" "LEGION_GDN_DECODE_GPU=1"

# 3. Is --numa auto's per-node pinning right? The nest split says both sockets already carry the
#    same bytes while their roofs do not match (node0 six DDMs at 104 GB/s, node8 eight at 146), so
#    letting the OS place the pages is the cheap test of whether auto is costing us the difference.
run "B4-numaoff" "--numa off" ""

# 4. Control, last, with the same per-arm profile rule: the batch's own drift bar.
run "B4-base" "" ""
