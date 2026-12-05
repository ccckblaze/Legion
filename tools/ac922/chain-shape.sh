#!/bin/bash
# The step-shape sequence, run once the arm in flight has finished (see tools/ac922/run-after.sh).
#
# Both halves read the same number - a warm turn's `queue_ms` - in the two shapes production actually
# runs, each against the half-bytes step (`--long-pipeline-micro 2048`) that S66.3 predicts halves the
# step and therefore halves the floor. Parking stays off: S66.2 closed the pool hypothesis, and a
# parked pass costs 17 minutes of lane.
#
#   tools/ac922/chain-shape.sh
set -uo pipefail
cd /data/work/legion || exit 2
mv -f eval/r5t.sh.new eval/r5t.sh
cp -a /data/work/legion/r5t /data/work/legion/r5t-gate
RT_PARK=0 RT_ARMS="u_storm u_storm_m2048" bash eval/r5t.sh
cp -a /data/work/legion/r5t /data/work/legion/r5t-storm
RT_PARK=0 RT_ARMS="u_wave u_wave_m2048" bash eval/r5t.sh
echo "chain-shape done $(date +%T)"
