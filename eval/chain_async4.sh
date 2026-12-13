#!/bin/bash
# Wait for the hostcost4 measurement boot to finish, then run the 2-boot first read of the
# --long-dataflow-async pair.  Detached with setsid so an ssh drop cannot orphan it.
cd /data/work/legion || exit 2
echo "$$ chain started $(date -Is) waiting on ${WAIT_PID}" > f5/async4.chain.log
while kill -0 "${WAIT_PID}" 2>/dev/null; do sleep 30; done
echo "$(date -Is) hostcost4 gone, launching async4 (2 boots)" >> f5/async4.chain.log
A4_ARMS="base1: async2:--long-dataflow-async" bash eval/async4.sh >> f5/async4.out 2>&1
echo "$(date -Is) async4 rc=$?" >> f5/async4.chain.log
