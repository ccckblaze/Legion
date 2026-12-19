#!/bin/bash
# Chain 2: the decode-window shape sweep, queued behind chain 1 so the lane never idles.
# Why these arms: a group's round bills its dense read per sequence, so the only way a deep window
# amortizes the 2.9 GB/token dense term is more sequences per group.  `--pipeline-min-group` is
# exactly that knob (default 2; our lane runs 1), and 4 drops the window below two groups, which
# the engine runs as whole steps (one step for every row).
#   mg2  --pipeline-min-group 2   2 groups x 2 sequences
#   mg4  --pipeline-min-group 4   whole steps: one batched step for all 4 rows
#   bse  (lane as configured)     control, min-group 1
# Order is mirrored (mg2 mg4 bse | bse mg4 mg2) so no arm owns both an early and a late boot slot.
# --long-dataflow-async is NOT here: #62(3) closed it as a no-op on this shape.
cd /data/work/legion || exit 2
mkdir -p f5/shape4
while ! grep -q "T4 DONE" f5/tally4/chain.out 2>/dev/null; do sleep 20; done
sleep 45
{
  echo "$(date +%H:%M:%S) W chain1 done, starting chain 2"
  T4_OUT=f5/shape4 T4_ARMS="mg2 mg4 bse bse mg4 mg2" \
  T4_BIN_mg2=/data/work/legion/bin-coinit T4_FLAG_mg2="--pipeline-min-group 2" \
  T4_BIN_mg4=/data/work/legion/bin-coinit T4_FLAG_mg4="--pipeline-min-group 4" \
  T4_BIN_bse=/data/work/legion/bin-coinit T4_FLAG_bse="" \
  bash eval/shape4.sh
  echo "$(date +%H:%M:%S) W chain2 exit=$?"
} > f5/shape4/watch.out 2>&1
