#!/bin/bash
# s86gchain.sh - ladder between the shape arms and the quality gate (replaces the tail of s86dchain).
cd /data/work/legion || exit 2
while pgrep -f "eval/s86c.sh" >/dev/null 2>&1; do sleep 20; done
echo "GCHAIN-START $(date -Is)"
bash eval/s86e.sh
echo "GCHAIN-LADDER-END $(date -Is)"
bash eval/s85q.sh
echo "GCHAIN-END $(date -Is)"
