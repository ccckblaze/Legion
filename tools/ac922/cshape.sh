#!/bin/bash
# C-ladder at a shallow window: does aggregate scale with the number of groups in flight?
#
# usage: cshape.sh <port> <log> [win_tokens] [gen_tokens] ["c1 c2 ..."]
#
# Why this shape (docs/ac922-nvfp4-loop-ops.md #60.9): with `--pipeline-groups G` over S stages,
# a round can only put work on as many devices as it has pieces in flight, and
# `src/model/core/exec/pipe.rs` hands the launch to the pool only when `passes.len() > 1`. At C=2
# on six cards the measured round was 9.4 ms with 6.2 ms of it host submit and each card busy
# 24% - so the structural condition for an aggregate that multiplies is pieces in flight >= stages.
# The arm reads that directly: `stage_busy` per card should climb with C, `submit_share` should
# fall, and the aggregate should beat 1x the C=1 stream well before C reaches the stage count.
#
# Shallow window on purpose: a deep one brings the `lend` veto (#60.4) into the same number, which
# is a different mechanism. Run this first, then the deep ladder, and don't mix the two.
#
# Two passes per arm (pass 1 warms residency), and any arm with "other" != 0 is void, not slow.
#
# Arm freshness (#60.10): the prompt body is keyed by the *label* (`ARM` in `aggbench.py`, and the
# permutation is over 104 prose units, so two different labels cannot collide). Two boots that run
# the same label therefore run the same text, and the second one hydrates from `--conv-disk`:
# `cached_tokens` ~ `prompt_tokens`, `warm: C`, and an aggregate inflated by the prefill it no
# longer pays. Measured 2026-12-12: the B1 ladder read warm at C=4/6/8/12 while the B0 ladder an
# hour earlier read cold, so the two were not the same measurement. Hence the prefix defaults to a
# fresh timestamp - a cold arm is the default, and a warm arm is something you ask for with WARM=1.
set -uo pipefail
export LB_API_KEY="${LB_API_KEY:?set LB_API_KEY}"
T=$(dirname "$0")/aggbench.py
PORT=${1:?usage: cshape.sh <port> <log> [win] [gen] [cs]}
LOG=${2:?usage: cshape.sh <port> <log> [win] [gen] [cs]}
WIN=${3:-8192}
GEN=${4:-2048}
CS=${5:-"1 2 4 6 8"}
LP=${6:-cs$(date +%m%d-%H%M%S)}
[ "${WARM:-0}" = 1 ] && LP="${LP}-w"
echo "CSHAPE-START $(date +%T) label_prefix=$LP win=$WIN gen=$GEN cs=$CS warm=${WARM:-0}"
for c in $CS; do
  for k in 1 2; do
    # WARM=1 sends both passes with one label, so pass 1 is the fill and pass 2 the measurement.
    kk=$k; [ "${WARM:-0}" = 1 ] && kk=1
    printf "[C=%s pass %s] %s " "$c" "$k" "$(date +%T)"
    out=$(timeout 3600 python3.11 "$T" "$LP-c$c-$kk" "$c" "$WIN" "$GEN" "$PORT" "$LOG")
    echo "$out"
    case "$out" in *'"other": 0'*) ;; *) echo "   !! foreign requests in this window - arm is void";; esac
    # Regime, printed beside the number rather than inferred from it afterwards.
    echo "   $(printf '%s' "$out" | sed -n 's/.*"cold": \([0-9]*\).*"warm": \([0-9]*\).*/cold=\1 warm=\2/p')"
    sleep 2
  done
done
echo CSHAPE-DONE
