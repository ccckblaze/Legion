#!/bin/bash
# s87l.sh - the loop-tier margin dump (docs/ac922-nvfp4-loop-ops.md 59.15), dev lane cards 2,5.
# The replay proved the deep-window empty answer is decision-level (ignore_eos retrieves the code);
# what is still missing is the number: how far ahead of the answer sits EOS at prompt-end, and
# whether the same text without the loop tier on the same binary keeps the ordering sane.
#   arm L1: loop t2, --spec-depth-stop 1  -> the drafter is off at the cliff position (adaptive.rs:43,
#         n_past > 1 stops drafting), so the dump is the target model's own first-token row.
#   arm L0: the same lane without --loop, same depth gate - the control.
# Fresh tiers per arm (loop and non-loop shapes cannot share one directory; docs 59.12).
# Nothing here touches production's cards (0,1,3,4) or port (8090).
cd /data/work/legion || exit 2
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export PORT=8099 LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AGG_URL=http://127.0.0.1:$PORT PM_URL=$AGG_URL
key() { sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env.dev lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
export AGG_MODEL=qwen3.8-flash-next-test
LOOP="--loop /data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2 --loop-depth 2 --spec-draft /data/models/LLM/legion-models/mtp-qfn-loop64-Q8_0.gguf"
up() { for i in $(seq 1 200); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok && return 0; sleep 5; done; return 1; }

arm() { # $1 name, $2 arm flags
  echo "=== S87L $1 begin $(date -Is)"
  LEGION_ARM="$2" bash legion-lane.sh 2 restart > f6/s87$3.boot.log 2>&1 \
    || { echo "S87L-BOOTFAIL $1"; tail -6 f6/s87$3.boot.log; return 4; }
  up || { echo "S87L-NOHEALTH $1"; tail -6 f6/s87$3.boot.log; return 5; }
  L=$(ls -t logs/legion-2-*.log | head -1)
  echo "  boot=$L $(grep -aoE 'windows=[0-9.]+|expert cache layers=[0-9]+ slots=[0-9]+' "$L" | tr '\n' ' ' | cut -c1-120)"
  PM_TAG=$1 python3.11 -u eval/looppm.py 2>&1 | tee f6/looppm-$1.txt | cut -c1-150
  bash legion-lane.sh 2 stop > /dev/null 2>&1
  echo "=== S87L $1 end $(date -Is)"
}

arm L1 "$LOOP --spec-depth-stop 1 --conv-disk /data/cache/conv-tier-s87l1" 1
arm L0 "--spec-depth-stop 1 --conv-disk /data/cache/conv-tier-s87l0" 0
echo S87L-DONE $(date -Is)
