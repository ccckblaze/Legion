#!/bin/bash
# Does a cold deep prompt have to cost the streams that are ALREADY decoding?  AC922 #459.33.
#
# This is the batch that reads the pass condition #459.33 set, and storm-shape-arm.sh cannot:
# with eight rows entering cold together, every row is a prefill row, so there is no warm cohort
# left to shade and `shading_ratio` has nothing to divide. The clean contrast in boot 130434 had
# one warm row riding beside three cold ones and it read tg 1.17 against 22.24 in the same boot -
# a 19x shading ratio and a 13x aggregate gap (5.8 vs 75 tok/s) on the same box at the same depth.
#
# So: warm the tier on one fixed corpus (SY_WARM_SEED), get WN rows decoding, then drop ONE cold
# row of a seed no arm has used (storm-yield.sh hashes the arm name into it) and read what the
# ready streams actually got while that prompt read.
#
#   pass: tg_warm_shaded_p50 1.17 -> >= 10   (shading_ratio 19 -> <= 2)
#   and   tg_warm_clean_p50 ~22 must not fall - a ticket that wins by starving the cold row is
#         charging the prefill side, which is the side we agreed to let pay, not this one.
#   also: cold_pf must not blow up. If max-batch-tokens has to drop to 2048 to win, the cold
#         prompt should cost under ~4x its steps at 8192.
#
# storm-yield.sh takes and hands back the lane itself (lock + trap restore), so this wrapper only
# sequences the arms. Run it with the cards free; it refuses while an engine is live.
#
# env: SH_ARMS (space-separated names to run), WIN, WN, DELAY, BIN, BASE_SEED,
#      WGEN (tokens each cohort decodes), CLEAN (clean-control cohort size)
set -u
SRC=${SRC:-/data/work/legion-src-tier}
BIN=${BIN:-/data/work/legion/bin-hol}
WIN=${WIN:-131000}
WN=${WN:-4}
DELAY=${DELAY:-70}
BASE_SEED=${BASE_SEED:-20261202}
WGEN=${WGEN:-700}
CLEAN=${CLEAN:-4}

arm_extra() {
  case "$1" in
    SH-base)   echo "" ;;
    SH-ps2)    echo "--prefill-slots 2" ;;
    SH-ps1)    echo "--prefill-slots 1" ;;
    SH-gather) echo "--admit-gather-ms 5" ;;
    SH-async)  echo "--long-dataflow-async" ;;
    SH-base2)  echo "" ;;
    *) echo "unknown arm $1" >&2; return 1 ;;
  esac
}

# SH-gather is dropped: --admit-gather-ms only reorders the cold rows among themselves, and the
# shape batch already prices it. What decides #459.33 is whether a cold read still shades a ready
# cohort, so the arms are the ones that touch the window, plus a repeat to bound boot drift.
for name in ${SH_ARMS:-"SH-base SH-ps2 SH-async SH-base2"}; do
  extra=$(arm_extra "$name") || exit 1
  # warm corpus shared across arms (that is the point: they must all face the same ready streams),
  # cold corpus hashed per arm by storm-yield.sh so no arm rides another arm's storm
  tier=/data/cache/conv-tier-sh
  mkdir -p "$tier"
  echo "[$(date -Iseconds)] === $name extra='$extra' ==="
  SY_ARM="$name" SY_CARDS=4 SY_PORT=8099 SY_BIN="$BIN" SY_TIER="$tier" \
    SY_WIN="$WIN" SY_WARM_N="$WN" SY_WARM_GEN="$WGEN" SY_DELAY="$DELAY" SY_PRIME=1 \
    SY_CLEAN_N="$CLEAN" \
    SY_WARM_SEED="$BASE_SEED" SY_EXTRA="$extra" \
    bash "$SRC/eval/storm-yield.sh" < /dev/null 2>&1 | tail -6
  log=$(ls -1t /data/work/legion/logs/legion-4-*.log 2>/dev/null | head -1)
  [ -f "/data/work/legion/$name.log" ] && log="/data/work/legion/$name.log"
  [ -n "$log" ] && [ -f "$log" ] && echo "SHADE $name $(python3 "$SRC/eval/revivehit.py" "$log")"
done
