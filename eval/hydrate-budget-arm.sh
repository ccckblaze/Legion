#!/bin/bash
# H1: does the per-step revival allowance actually gate the revival wall on the storm shape?  AC922 #459.32.
#
# #459.24 closed the mechanism on dev short-window arms: every trip carried exactly 256 MB and the
# trip interval equalled that arm's STEP PERIOD (36-71 ms), so revival wall = trips x step period.
# #459.32 put the same ruler on real production traffic and the multiplier is not milliseconds but
# SECONDS TO MINUTES: 98 uploads moved 24,286 MiB in 1239 s (19.6 MiB/s mean) while the copies
# inside a burst run at 4,200 MiB/s, and 10/22 deep rows came back at cached_tokens=0. The rows
# that revived are the ones that waited LONGEST (queue p50 108 s versus 5.1 s for the cold ones),
# and one row hit the 600 s starve guard and entered past budget.
#
# So the cheap question is the one #459.14 and #459.24 never asked: budget 256 versus 1024 both
# need many trips. `--conv-disk-hydrate-budget 0` is documented (lm.rs:8148) as "the whole plan in
# one attempt" - the pre-D1 shape - and has never been measured, let alone on a shape whose steps
# are seconds long.
#
# Read revivehit.py, not agg: a revival that gets faster without moving the warm aggregate is
# still a win, because the miss rows are re-prefilling 131K tokens each. Pass = gap_big_p90 well
# under 51.5, mean_mib_s up by an order of magnitude, cold_share under 2/22, and step_ms not
# blown (if one attempt costs 30 s the decode band pays for it, and the answer is drain-until-a
# TIME budget, not this flag).
#
# A revival is read-only, so the three arms share ONE seeded tier and each boot starts clean.
# The seed pass is the expensive one (8 x 131K cold prefills); run it once, then the arms.
#
# Needs the 4 cards: fw-ladder.sh refuses to boot while an engine is live.
#   legion-lane.sh 4 stop;  HB_SEED=1 bash eval/hydrate-budget-arm.sh;  bash eval/hydrate-budget-arm.sh
set -u
SRC=${SRC:-/data/work/legion-src-tier}
FW=$SRC/eval/fw-ladder.sh
BIN=${BIN:-/data/work/legion/bin-hol}
TIER=${TIER:-/data/cache/conv-tier-h1}
SEED=${SEED:-20261202}
WIN=${WIN:-131000}
GEN=${GEN:-2048}
N=${N:-8}

run() { # name extra-flags
  echo "[$(date -Iseconds)] === $1 extra='$2' ==="
  LD_ARM="$1" LD_CARDS=4 LD_PORT=8099 LD_BIN="$BIN" LD_TIER="$TIER" \
    LD_WIN="$WIN" LD_GEN="$GEN" LD_SEQ="$N" LD_EXTRA="$2" LD_TIMING=2 \
    CS_SEED="$SEED" bash "$FW" < /dev/null 2>&1 | tail -3
  # fw-ladder.sh copies the boot's log to $OUT/<arm>.log; read that, not the lane directory,
  # so a lane restart racing the arm cannot attribute the wrong boot.
  L=/data/work/legion/$1.log
  [ -f "$L" ] && echo "HIT $1 $(python3 "$SRC/eval/revivehit.py" "$L")"
}

if [ "${HB_SEED:-0}" = "1" ]; then
  rm -rf "$TIER"; mkdir -p "$TIER"
  run "H1-seed" ""
  echo "seeded $TIER - now run without HB_SEED for the three arms"
  exit 0
fi

run "H1-256" ""
run "H1-1024" "--conv-disk-hydrate-budget 1024"
run "H1-0" "--conv-disk-hydrate-budget 0"
