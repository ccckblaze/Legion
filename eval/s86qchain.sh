#!/bin/bash
# s86qchain.sh - quality gate right after the capacity arms: the binary that goes to production has
# to retrieve at full window both cold and out of the tier (docs 59.3 gate B is one session; this is
# the needle trio), and the shape claim above needs the warm self-consistency gate to be green.
cd /data/work/legion || exit 2
while kill -0 $(cat f6/s86.pid 2>/dev/null || echo 0) 2>/dev/null; do sleep 30; done
echo "QCHAIN-START $(date -Is)"
bash eval/s85q.sh
echo "QCHAIN-END $(date -Is)"
