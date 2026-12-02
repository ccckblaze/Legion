#!/bin/bash
# AC922 #459.38: the missing rung of the micro ladder at the true full window.
#
# Why this and not another scheduling arm: cold prefill is ~93% of the engine's wall clock in the
# production boot, and the anatomy's byte equation says a prompt step costs the expert set once per
# step (a mixed round is 41 GB against a decode round's 5-7 GB). So the number of steps per prompt
# IS the aggregate. Section 4.53.6 priced that at 131K: micro 1024 -> 4096 gave deep prefill -55%,
# deep decode tg +69%, prefill bytes /3.68 and short-request ttft -83.7%. It is not adopted, because
# at the certified full window 4096 dies in the unified-memory spill path even after returning
# 465 MiB/card of slack with --no-expert-cache-fill-prompt-room (lane.env 93-98, SS458.1).
#
# The gap in the evidence: 2048 was never priced. The buffer scales with the chunk (510 MiB at
# 1024, so ~1020 at 2048 against compute_spill_max_mib=2150), and 2048 halves the step count, i.e.
# it should carry about half of 4.53.6's prize. 3072 is already recorded as spilling at this
# geometry, so the ladder to price is 1024 / 2048 / 2048+slack, and the first gate is not speed:
# errs=0, no spill line, no 500, engine alive through 4 x 261,893.
#
# Speed is read as wall + aggregate + tg by others (deepprobe), and a mixed intrusion probe prices
# what the storm does to streams that are already decoding - the shape production actually serves.
#
# Last arm is the bump binary at the certified micro: d4785860's read-failure slot hygiene is the
# only content of this bump that touches our path, and this arm is its regression gate (it must tie
# B5-m1024). See anatomy 28 for why --paged-quant-decode is not an arm.
set -u
SRC=${SRC:-/data/work/legion-src-tier}
FW=$SRC/eval/fw-ladder.sh
HOL=${HOL:-/data/work/legion/bin-hol}
BUMP=${BUMP:-/data/work/legion/bin-bump}
WIN=${WIN:-261893}
GEN=${GEN:-2048}
N=${N:-4}
BASE_SEED=${BASE_SEED:-20261202}
SEED=${SEED:-/data/work/expert-profile-legion.bin}
ENV_BASE=${ENV_BASE:-RUST_LOG=info,legion::engine::lm::host_time=debug}
MON=${MON:-$SRC/eval/nest-sample.sh}
TIMING=${TIMING:-0}
# The mixed intrusion probe runs inside each arm's boot (fw-ladder's LD_MIX), because it prices the
# thing the micro ladder is for: how long the engine stays busy with someone else's prompt.
LD_MIX=${LD_MIX:-1}

run() { # name bin micro extra
  local arm=$1 bin=$2 micro=$3 extra=$4
  if [ -n "${SI_ONLY:-}" ] && ! echo " $SI_ONLY " | grep -q " $arm "; then
    echo "[$(date -Iseconds)] skip $arm (not in SI_ONLY)"; return 0
  fi
  local slug=$(echo "$arm" | tr -cd 'a-z0-9' | tr 'A-Z' 'a-z')
  local tier=/data/cache/conv-tier-$slug
  local prof=/data/work/legion/profile-$slug.bin
  rm -rf "$tier"; mkdir -p "$tier"
  cp -f "$SEED" "$prof" || { echo "[$(date -Iseconds)] ABORT no seed profile"; return 1; }
  echo "[$(date -Iseconds)] === $arm bin=$(basename "$bin") micro=$micro extra='$extra' ==="
  [ -x "$MON" ] && bash "$MON" start "/data/work/legion/$arm.nest" >/dev/null 2>&1
  LD_ARM="$arm" LD_CARDS=4 LD_PORT=8099 LD_BIN="$bin" LD_TIER="$tier" \
    LD_WIN="$WIN" LD_GEN="$GEN" LD_SEQ="$N" LD_MICRO="$micro" \
    LD_EXTRA="$extra --expert-profile $prof" LD_TIMING="$TIMING" \
    LD_MIX="$LD_MIX" \
  LD_ENV="$ENV_BASE ${5:-}" CS_SEED="$BASE_SEED" bash "$FW" < /dev/null 2>&1 | tail -3
  [ -x "$MON" ] && bash "$MON" stop >/dev/null 2>&1
  local log=/data/work/legion/$arm.log
  if [ -f "$log" ]; then
    # The hard gate first: the spill path is what killed 4096 here, and it is quiet in the aggregate.
    echo "GATEV $arm spill=$(grep -icE 'unified memory|out of VRAM for a step|spill' "$log") http500=$(grep -c ' 500' "$log") fatal=$(grep -icE 'fatal|CUDA error|invalid argument' "$log")"
    echo "SHAPE $arm $(python3 "$SRC/eval/revivehit.py" "$log")"
  fi
}

# 1. Control: the certified shape, same session, so the two later arms read against a fresh bar.
run "B5-m1024" "$HOL" 1024 ""
# 2. The missing rung.
run "B5-m2048" "$HOL" 2048 ""
# 3. The missing rung with 465 MiB/card returned to it (the flag 4.53 kept in reserve for exactly this).
run "B5-m2048nr" "$HOL" 2048 "--no-expert-cache-fill-prompt-room"
# 4. The bump binary, certified micro: regression gate for d4785860 on our path.
run "B5-bump" "$BUMP" 1024 ""
# 5. The single-stage scoping lifted (LEGION_DEBUG_GATE_STAGES=1, our patch, default off): with it
#    a split's prompt steps copy only the experts their tokens route to, which the gate's own module
#    doc prices at 42% of a layer's experts untouched by a 2K-token step and 29% at 8K, and says the
#    output does not change. The read is the mixed round's bytes (cheap-rounds/logband), not tg
#    alone; a panic here means the per-stage gate is not wired, which is itself the answer.
run "B5-gate" "$BUMP" 1024 "" "LEGION_DEBUG_GATE_STAGES=1"
# 6. The money arm: the kept prompt graphs sold to buy the chunk. Three graphs a stage hold
#    ~1.5 GiB a card at the certified step (long_mib ~510), and free_mib is 1359-2014, which is why
#    4096 (a ~2 GiB step buffer) died at the full window while 1024 was certified. Keep one graph:
#    the rebuilt step costs ~50 ms (built=true launches 120 against 70) and a 4096-token step reads
#    the expert set 4x less often. Gate first: spill/http500/fatal must be 0.
run "B5-pg1-4096" "$BUMP" 4096 "--prompt-graphs 1"
echo "[$(date -Iseconds)] B5-DONE"
