#!/bin/bash
# The round-economy arms (AC922 #459.36): does interleaving cheap decode-only rounds buy tg?
#
# Shape of the evidence (docs/ac922-decode-window-anatomy.md 26): a prompt-bearing round moves
# ~46 GB of experts and takes ~0.44 s, and tg = rounds/second, so the whole first batch of shape
# flags moved nothing. A round carrying ONLY the decoding rows moves what their own picks miss of
# the cache the long prompt left filled (`long prompts keep the hottest cached experts
# kept_mib=4160..5997` in every boot's log). If that is half the bytes, N extra rounds per step
# are worth tg x (16+N)/16 for the same factor of prefill - the trade the thread's principle asks
# for (decode first, PP gives way). The `decode step timing` lines the extra steps produce ARE the
# price list: rows, step_ms, decode_model_gb, with the prompt steps interleaved.
#
# Control at the front AND the back: #459.31 measured 1.2% boot-to-boot drift, and every one of
# these arms is a different binary from the ones batch 1 ran (bin-ilv, env-gated, K=0 for the
# controls), so IL-base is what the k-arms are read against, not SS-base.
#
# Needs the 4 cards, and refuses to run while an engine is live (fw-ladder.sh's own rule):
#   legion-lane.sh 4 stop;  bash eval/storm-ilv-arm.sh;  legion-lane.sh 4 restart
#
# What the bandwidth picture says (anatomy 26.4): the storm's 103 GB/s is four GPUs at about 26
# GB/s each, which is the per-GPU C2C figure, so the aggregate moves when a round needs FEWER
# BYTES, not when it is scheduled differently. Arms cut bytes by keeping more or less of the cache through
# the borrow, up and down from what the loader measures), three test the scheduling claim directly, one puts
# the two together - which is where an interleave would pay if it pays at all.
#
# Batch 2 says `--prefill-chunk` is not the dial: with it at 1024 the storm's steps stayed at
# chunk_tokens=[8192] and step_ms 6.5 s, and the arm's aggregate matched the control (wall 850.8
# against 850.1), because on this path a chunk is capped by the step's token budget rather than
# by the chunk size (`big = self.lent && !self.lent_short`, lm.rs:9673; the budget comes from
# `--long-batch-tokens`/`--max-batch-tokens`). So the MB- arms move the number that decides how
# many tokens share one expert sweep, and which of the two caps us is itself an answer: read the
# arms' own `chunk_tokens=` after the batch, before pricing either one.
set -u
SRC=${SRC:-/data/work/legion-src-tier}
FW=$SRC/eval/fw-ladder.sh
BIN=${BIN:-/data/work/legion/bin-ilv}
WIN=${WIN:-131000}
GEN=${GEN:-2048}
N=${N:-8}
BASE_SEED=${BASE_SEED:-20261202}
PROBE=${PROBE:---prompt-step-stats}
MON=${MON:-$SRC/eval/nest-sample.sh}
ENV_BASE=${ENV_BASE:-RUST_LOG=info,legion::engine::lm::host_time=debug}

run() { # name extra-flags extra-env timing
  local arm=$1 extra=$2 armenv=$3 timing=${4:-2}
  if [ -n "${SI_ONLY:-}" ] && ! echo " $SI_ONLY " | grep -q " $arm "; then
    echo "[$(date -Iseconds)] skip $arm (not in SI_ONLY)"
    return 0
  fi
  local tier=/data/cache/conv-tier-$(echo "$arm" | tr -cd 'a-z0-9' | tr 'A-Z' 'a-z')
  rm -rf "$tier"; mkdir -p "$tier"
  echo "[$(date -Iseconds)] === $arm extra='$extra $armenv' tier=$tier ==="
  [ -x "$MON" ] && bash "$MON" start "/data/work/legion/$arm.nest" >/dev/null 2>&1
  LD_ARM="$arm" LD_CARDS=4 LD_PORT=8099 LD_BIN="$BIN" LD_TIER="$tier" \
    LD_WIN="$WIN" LD_GEN="$GEN" LD_SEQ="$N" LD_EXTRA="$extra $PROBE" LD_TIMING="$timing" \
    LD_ENV="$ENV_BASE $armenv" CS_SEED="$BASE_SEED" bash "$FW" < /dev/null 2>&1 | tail -3
  [ -x "$MON" ] && bash "$MON" stop >/dev/null 2>&1
  local log=/data/work/legion/$arm.log
  [ -f "$log" ] && echo "SHAPE $arm $(python3 "$SRC/eval/revivehit.py" "$log")"
}

# GS-stats is a read-only arm, not a comparison: while a long prompt holds the cache each stage
# keeps ONE mixed graph (`LENT_MIXED_KEPT = 1`, exec.rs:489) instead of the three it keeps
# otherwise, and the one number that would explain the step from one decoding row to two (anatomy
# 26.6: +114 ms of every round at the same 41 GB) is whether that shape is being built again and
# again. The flag prints the kept graphs and the drops and changes nothing else, so this arm's
# SHAPE doubles as a third control with the cause attached.
run "IL-base"  ""                            "LEGION_DECODE_INTERLEAVE=0"
run "IL-k16"   ""                            "LEGION_DECODE_INTERLEAVE=16"
# The same pair with the step-timing instrumentation off. LEGION_DEBUG_STEP_TIMING=2 costs wall on
# every step (#459.31 measured +74% on one shape), and an interleaved round is a whole extra step,
# so the price list above is an upper bound on the instrumentation and the honest tg/wall verdict
# is here: k16t0 against baset0 is the arm pair a decision gets made on.
run "IL-baset0" ""                           "LEGION_DECODE_INTERLEAVE=0" 0
run "IL-k16t0"  ""                           "LEGION_DECODE_INTERLEAVE=16" 0
run "KC-keep8g" "--prefill-keep-cache 8192" "LEGION_DECODE_INTERLEAVE=0"
run "KC-keep2g" "--prefill-keep-cache 2048"   "LEGION_DECODE_INTERLEAVE=0"
run "MB-mbt16k" "--max-batch-tokens 16384"  "LEGION_DECODE_INTERLEAVE=0"
run "MB-lbt32k" "--long-batch-tokens 32768" "LEGION_DECODE_INTERLEAVE=0"
run "IL-both"  "--prefill-keep-cache 8192"    "LEGION_DECODE_INTERLEAVE=16"
run "GS-stats" "--stage-graph-stats"         "LEGION_DECODE_INTERLEAVE=0"
run "IL-base2" ""                             "LEGION_DECODE_INTERLEAVE=0"
