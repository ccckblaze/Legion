#!/bin/bash
# s86c.sh - is the 4-card aggregate capped by our own grouping, not by the workload?
#
# pipe.rs:112 groups_of(n, n_groups, min_group) = min(n_groups, n / min_group). The lane runs
# --pipeline-groups 4 --pipeline-min-group 1, so with four full windows decoding it forms FOUR
# groups of ONE sequence: every round carries one sequence (this boot: seqs=1 in 500/500 timed
# rounds), so no weight read is ever shared between sequences and the wave's aggregate is one
# stream's speed, not four. min_group=2 makes it 2 groups x 2 sequences; min_group=4 makes
# groups_of return 0, which is the whole-step path (all sequences in one step).
#
# The 59.6 claim that subgroup_steps=0 proved "there was never a second row to batch" is a
# bookkeeping blind spot, not a fact: pipe.form() moves the sequences out of `decoding`
# (pipe.rs:79 std::mem::take), and formation_note is then called with waiting = decoding.len() = 0
# (pipe.rs:267-272), which bills single_seq_steps (pipe.rs:206). A pipelined boot therefore reads
# single_seq_steps ~= veto_shape whatever the real concurrency is - which is exactly the 301/300
# we saw. max_decoding=4 in the same windows says four sequences were live.
#
# Same mirror/budget as the tight arm, so the only variable is the shape. Judge on sum(ctok)/span
# of the second (warm) pass, plus the seqs histogram, which is the proof the shape took.#
# A third variable turned up while reading the gates: the lane runs --spec-max-batch 4, and
# spec/adaptive.rs:8 (adaptive_k) and :26 (cost_model_gated) both stop drafting at
# batch >= max_batch, where batch is the whole pipe (pipe.rs: plan_step gets pipe.len()). Four
# decoding sequences therefore run with NO drafts - which is what the boot shows (rows=1 in 500 of
# 503 rounds; rows is the verify-padded rows of one sequence, pipe.rs:325). Upstream's default is 8
# (spec/mod.rs:406), so s8/g2s8 put the drafter back at C=4. Upstream's own C=4 bill for the two
# shapes (pipe.rs:99-107: 110 with MTP as 2x2, 94 without against 101 whole steps) is what the pair
# of arms separates: shape and drafter, one variable at a time.

cd /data/work/legion || exit 2
export PORT=8099 LEGION_HOST_BIND=127.0.0.1
export LEGION_PORT=$PORT AB_URL=http://127.0.0.1:$PORT LB_URL=http://127.0.0.1:$PORT
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
MIRROR="--resident-window-budget 1056768 --kv-host-tokens 1114112"
DISK="--conv-disk /data/cache/conv-tier-s85c"
for A in "g2 --pipeline-min-group 2" "g4 --pipeline-min-group 4" "s8 --spec-max-batch 8" "g2s8 --pipeline-min-group 2 --spec-max-batch 8"; do
  set -- $A
  TAG=$1; shift
  echo "@@@@ SHAPE $TAG $* $(date -Is)"
  bash eval/larm.sh 4 "$TAG" "$MIRROR $* $DISK" "4 4"
  L=$(ls -t logs/legion-4-*.log | head -1)
  echo "  seqs/rows histogram ($L):"
  grep -aoE "seqs=[0-9]+ rows=[0-9]+" "$L" | sort | uniq -c | sort -rn | head -5 | sed 's/^/    /'
  echo "  formation bill (last 3 lines, whole-second windows, sums are per-window):"
  grep -a "decode window formation" "$L" | tail -3 | grep -oE "(formed|shape|single_seq_steps|subgroup_steps|max_decoding|starved)=[0-9]+" | paste -sd' ' - | sed 's/^/    /'
  free -g | awk 'NR==2{print "  ram: used",$3,"avail",$7}'
done
echo "S86C-DONE $(date -Is)"
