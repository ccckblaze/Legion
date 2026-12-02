#!/bin/bash
# Layer 0 on the storm shape: does the cold prefill band still cost the early rows their decode?  AC922 #459.32.
#
# #459.32 corrected the story. Real traffic (boot 132123) let ten 131K rows in ~100 s apart, and
# every one of them ended its 2048 tokens in the same window (done 826-831 s), yet tg ran from
# 2.5 to 9.3 tok/s: the rows admitted early spent most of their life inside the cold prefill
# band, sampling once per step. eval/revivehit.py scores that as a slope - here
# `tg_slope_per_100s = 1.59` with `tg_r = 0.75` - because NO AGGREGATE CAN SEE IT (the aggregate
# over that boot is 24.7 tok/s and would read the same whether the band or the queue was at fault).
#
# Revival is NOT the suspect: grouped per revival it costs 1-47 s per row, 5.78 s of engine copies
# in total, take_ms 0. So these arms do not touch the cold tier at all.
#
# Pass condition, read per arm from revivehit.py:
#   tg_slope_per_100s -> ~0  AND  tg_ratio -> ~1  AND  the window still closes together
#   (if the slope flattens but done spreads out, the band just moved and the wall did not improve).
# Secondary: queue_ms must stop being an arithmetic run, and starve_breaches 1 -> 0.
#
# Every arm must face genuinely cold rows, or arm 2 rides arm 1's tier and measures a revival
# instead of a storm (the bug storm-yield.sh had). The fix is a FRESH EMPTY TIER per arm, not a
# fresh seed: the prompts stay identical across arms so the only variable is the flag under test.
# Every one of these flags changes what is batched, so greedy text can move: three gates.
#
# Needs the 4 cards. fw-ladder.sh refuses to boot while an engine is live:
#   legion-lane.sh 4 stop;  bash eval/storm-shape-arm.sh;  legion-lane.sh 4 restart
set -u
SRC=${SRC:-/data/work/legion-src-tier}
FW=$SRC/eval/fw-ladder.sh
BIN=${BIN:-/data/work/legion/bin-hol}
WIN=${WIN:-131000}
GEN=${GEN:-2048}
N=${N:-8}
BASE_SEED=${BASE_SEED:-20261202}
# `--prompt-step-stats` (#836) is a step's host-side breakdown, logged for every prompt step of
# 1024 tokens or more: `prepare_ms` (graph build and plan), `inputs_ms`, `launched_ms`,
# `synced_ms` (the wait for the device), `output_ms`, `built` (whether this step built its graph),
# plus the kernel's reclaim/fault counters. The step timings say a storm step costs ~1.15 s on
# top of the ~0.57 ms per prompt token it carries, and that a step moving only 5.8 GB still costs
# 1.64 s, so the floor is NOT weight bandwidth -- and nothing in the tree has ever decomposed it.
# Logging only: the flag's own docs say it has no effect on what runs, so it stays on every arm
# and the trailing `SS-base2` control is the check that the claim holds on this box.
PROBE=${PROBE:---prompt-step-stats}

run() { # name extra-flags
  local arm=$1 extra=$2
  # SS_ONLY lets a batch be split across sessions (a long arm over a flaky link needs a
  # resume point); an arm name that is not in it is skipped without touching the tier.
  if [ -n "${SS_ONLY:-}" ] && ! echo " $SS_ONLY " | grep -q " $arm "; then
    echo "[$(date -Iseconds)] skip $arm (not in SS_ONLY)"
    return 0
  fi
  local tier=/data/cache/conv-tier-ss-$(echo "$arm" | tr -cd 'a-z0-9')
  local seed=$BASE_SEED
  rm -rf "$tier"; mkdir -p "$tier"
  echo "[$(date -Iseconds)] === $arm extra='$extra' tier=$tier seed=$seed ==="
  local extra="$extra $PROBE"
  LD_ARM="$arm" LD_CARDS=4 LD_PORT=8099 LD_BIN="$BIN" LD_TIER="$tier" \
    LD_WIN="$WIN" LD_GEN="$GEN" LD_SEQ="$N" LD_EXTRA="$extra" LD_TIMING=2 \
    LD_ENV="${LD_ENV:-RUST_LOG=info,legion::engine::lm::host_time=debug}" \
    CS_SEED="$seed" bash "$FW" < /dev/null 2>&1 | tail -3
  local log=/data/work/legion/$arm.log
  [ -f "$log" ] && echo "SHAPE $arm $(python3 "$SRC/eval/revivehit.py" "$log")"
}

# the control first, and again at the end: the boot-to-boot drift measured in #459.31 is 1.2%,
# so a single trailing control is not enough to call a slope change
run "SS-base" ""
run "SS-ps2" "--prefill-slots 2"
run "SS-ps1" "--prefill-slots 1"
run "SS-gather" "--admit-gather-ms 5"
run "SS-async" "--long-dataflow-async"
# #459.24: the one dial that the storm's arithmetic says moves the aggregate, and the one arm that
# decides whether it is real. `tg = 1000/round_ms` and `PP = chunk x tg`, with `round_ms = a + b x
# chunk`; 135 storm steps fit `b = 0.567 ms` at `a = 40 ms`. If a 1024-token round costs about the
# same as a 512-token one, then `b` is a fake slope (the round already reads the whole expert
# table, so its cost is fixed) and the chunk buys prefill only, never the aggregate.
run "SS-chunk1024" "--prefill-chunk 1024"
run "SS-chunk256" "--prefill-chunk 256"
run "SS-base2" ""
