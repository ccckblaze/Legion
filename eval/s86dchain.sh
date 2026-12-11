#!/bin/bash
# s86dchain.sh - tight mirror, then the grouping-shape arms, then the quality gate.
cd /data/work/legion || exit 2
while kill -0 $(cat f6/s86.pid 2>/dev/null || echo 0) 2>/dev/null; do sleep 30; done
echo "DCHAIN-START $(date -Is)"
bash eval/s86b.sh
bash eval/s86c.sh
echo "DCHAIN-MEASURE-END $(date -Is)"
bash eval/s85q.sh
echo "DCHAIN-END $(date -Is)"
