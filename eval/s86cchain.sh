#!/bin/bash
# s86cchain.sh - tight mirror arm first, then the quality gate. Both must be green before prod.
cd /data/work/legion || exit 2
while kill -0 $(cat f6/s86.pid 2>/dev/null || echo 0) 2>/dev/null; do sleep 30; done
echo "CCHAIN-START $(date -Is)"
bash eval/s86b.sh
echo "CCHAIN-TIGHT-END $(date -Is)"
bash eval/s85q.sh
echo "CCHAIN-END $(date -Is)"
