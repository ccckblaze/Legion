#!/bin/bash
# Price LEGION_DECODE_WALL_SHARE across shapes, one boot per arm, on the dev lane.
#
# The share is a multiplier on a step's own wall, so its price depends on how many rows
# the rounds serve and how long the prompt-bearing steps are. A 2-row boot says nothing
# about a 4-row one: the same 90 % is a dead weight with two rows and the only thing
# keeping riders alive in a cold storm. This walks the shares at a fixed row count; run
# it once per count to get the surface rather than a point.
#
# Usage: shareladder.sh <tag-prefix> [shares...]      (default: 90 45 0)
# env:   SW_FILLERS (decode rows beside the probe), SW_ROUNDS, SW_BIN, LEGION_LANE_PORT
#        - everything sharewall.py already reads, exported through to each arm.
set -uo pipefail
D=/data/work/legion
PRE=${1:?usage: shareladder.sh <tag-prefix> [shares...]}
shift || true
SHARES=${*:-"90 45 0"}
export SW_FILLERS=${SW_FILLERS:-2}
export SW_ROUNDS=${SW_ROUNDS:-2}
cd $D
echo "LADDER $PRE rows=$SW_FILLERS rounds=$SW_ROUNDS shares=[$SHARES] $(date -Is)"
for s in $SHARES; do
  echo "### ${PRE}_S$s $(date -Is)"
  ./eval/sharewall.sh "${PRE}_S$s" "$s" > "anchor/${PRE}_S$s.out" 2>&1
  python3.11 eval/swan.py "${PRE}_S$s" 2>&1 | tail -6
done
echo "SHARELADDER-DONE $PRE $(date -Is)"
