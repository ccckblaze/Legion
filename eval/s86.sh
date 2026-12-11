#!/bin/bash
# s86.sh - the capacity arm: the fourth full window never fitted the host mirror.
#
# S85 p4 (docs 59.6) killed two hypotheses and left one standing. The formation bill over the boot
# reads single_seq_steps=301 against subgroup_steps=0: there was never a step with two rows waiting
# that the shape rule refused, so `--pipeline-groups` has nothing to buy here. And veto_lend,
# veto_cache, veto_geometry are all zero, so the lend story in the anatomy doc is not this band's
# bottleneck either. What the boot actually did: a warm probe revived session 1 in 4.8 s, and minutes
# later the measured wave re-prefilled it cold (prefill_seconds=413.5).
#
# The arithmetic says why. `--kv-host-tokens 884736` mirrors 884736/262144 = 3.37 full windows, and
# the four-wave needs four mirrored at once (VRAM's 196608 is the working set of the rows in the
# window, not extra capacity, and the plan's own bytes confirm it: kv_host_tier_mib=24192 at
# 28.65 KiB/token). Raising the window budget without raising the mirror just admits a row that
# evicts another - which is exactly the p4 span 873.4 s against the old budget's 527.8 s.
#
# Host uses are independent in the plan (`src/engine/lm/plan.rs:210-214`: kv_host_tier, saved_states,
# tp_buffers, expert_host, host_weights, each summed from its own HostUse list) and `available` is
# only reported, so a bigger mirror does not tax the expert arena - it costs RAM, and the box has
# 321 GiB available with the whole lane up.
#
# Reads, in order of what they answer:
#   pass 1  - warms hydrate from S85's own tier directory, so this pass is the revive path;
#   pass 2  - the same wave with everything resident: the aggregate number the sweet spot is judged on.
# Per stream we want prefill_seconds < 60 inside the wave (no re-prefill) and then sum(ctok)/span.
cd /data/work/legion || exit 2
export PORT=8099 LEGION_HOST_BIND=127.0.0.1
export LEGION_PORT=$PORT AB_URL=http://127.0.0.1:$PORT LB_URL=http://127.0.0.1:$PORT
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
DISK="--conv-disk /data/cache/conv-tier-s85c"
echo "=== S86 start $(date -Is)  free:"; free -g | awk 'NR==2{print "  total",$2,"used",$3,"avail",$7}'
# host-token mirror, window budget, n per wave. 5 and 10 windows mirrored; the budget admits 4 and 6.
for A in "1310720 1056768 4" "2621440 1572864 6"; do
  set -- $A
  echo "@@@@ CAP host=$1 budget=$2 n=$3 $(date -Is)"
  bash eval/larm.sh 4 "h$1" "--resident-window-budget $2 --kv-host-tokens $1 $DISK" "$3 $3"
  free -g | awk 'NR==2{print "  after: used",$3,"avail",$7}'
done
echo "S86-DONE $(date -Is)"
