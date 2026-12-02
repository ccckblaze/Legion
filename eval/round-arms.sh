#!/bin/bash
# The three group shapes of AC922 #459.25: one boot each, because `--pipeline-groups` is a boot flag.
#
# Why these three: production runs `groups=4 / min-group=1`, which puts one sequence in a group, so
# every row pays its own read (measured: 3.87x the model bytes per token of a single stream, i.e. no
# sharing at all) and the whole aggregate comes from overlapping stages. `groups=2 / min-group=2` is
# the shape where a group's step could read the dense part once for two rows; `groups=1` never
# pipelines and runs the whole batch through `Worker::step`, the only shape the old instrumentation
# ever saw. The number that decides it: `GB/round(seqs=2)` against `GB/round(seqs=1)`.
#
# Needs the 4 cards, so production is stopped for the run. It is restored on EVERY exit path (a
# failed boot, an error in a storm, a Ctrl-C) - a lane left down is worse than an arm lost.
#
# env: ROUND_BIN (default /data/work/legion/bin-pipet) ROUND_GEN ROUND_SEQ ROUND_CARDS ROUND_GPUS
#      ROUND_ARMS ("name:extra;..."; default the three shapes of #459.26)
set -u
SRC=${SRC:-/data/work/legion-src-tier}
LANE=/data/work/legion/legion-lane.sh
OUT=/data/work/legion
BIN=${ROUND_BIN:-$OUT/bin-pipet}
GEN=${ROUND_GEN:-2048}
SEQ=${ROUND_SEQ:-"4 1"}
CARDS=${ROUND_CARDS:-4}
GPUS=${ROUND_GPUS:-0,1,3,4}
TAKEN=0

restore() {
  [ "$TAKEN" = 1 ] || return 0
  echo "[$(date -Iseconds)] restoring production on $CARDS cards"
  bash "$LANE" "$CARDS" restart >/dev/null 2>&1 || echo "RESTORE-FAIL: run legion-lane.sh $CARDS restart by hand"
}
trap restore EXIT

[ -x "$BIN" ] || { echo "no binary at $BIN"; exit 2; }
if pgrep -f "[s]erve --model" >/dev/null 2>&1; then
  echo "[$(date -Iseconds)] an engine is live: stopping the $CARDS-card lane"
  bash "$LANE" "$CARDS" stop >/dev/null 2>&1
  TAKEN=1
  sleep 5
fi

export CS_IGNORE_EOS=1 LD_BIN="$BIN" LD_GEN="$GEN" LD_SEQ="$SEQ" LD_TIMING=3
export LD_CARDS="$CARDS" LD_GPUS="$GPUS" LD_ROUNDS=1

# `;`-separated `name:extra-flag-list`, so one arm can be re-run alone (`ROUND_ARMS="RB-x:"`).
ARMS=${ROUND_ARMS:-"RA-g41:;RA-g22:--pipeline-groups 2 --pipeline-min-group 2;RA-g1:--pipeline-groups 1"}
IFS=';' read -ra LIST <<< "$ARMS"
for arm in "${LIST[@]}"; do
  LD_ARM=${arm%%:*}
  LD_EXTRA=${arm#*:}
  export LD_ARM LD_EXTRA
  echo "=== $LD_ARM extra='$LD_EXTRA' gen=$GEN seq='$SEQ' bin=$BIN"
  bash "$SRC/eval/fw-ladder.sh" || echo "$LD_ARM FAILED rc=$?"
done
echo "[$(date -Iseconds)] round arms done"
