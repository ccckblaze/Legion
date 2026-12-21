#!/bin/bash
# bparity.sh BIN ENVFILE TAG - boot lane with BIN/ENVFILE, run sbench det x3, log hashes, stop lane.
set -u
BIN=$1; ENVF=$2; TAG=$3
cd /data/work/legion
LEGION_LANE_ENV=$ENVF bash legion-lane.sh 2 stop >/dev/null 2>&1
sleep 8
LEGION_LANE_ENV=$ENVF bash legion-lane.sh 2 start > /data/work/legion-1221/bparity-$TAG-start.log 2>&1
for i in $(seq 1 40); do
  sleep 15
  curl -s -m 5 http://127.0.0.1:8092/health | grep -q "\"status\":\"ok\"" && break
done
curl -s -m 5 http://127.0.0.1:8092/health | head -c 60
echo
cd /data/work/ac922-strata-nvfp4/ac922/eval
SB_URL=http://127.0.0.1:8092 SB_ENG=/dev/null STRATA_API_KEY="sk-lm-yV9kn5x2:dOoZ2z9WRL8F3K4mjZvP" python3.11 sbench.py det > /data/work/qualgate/$TAG.det 2>&1
echo "BPARITY-$TAG done rc=$?"
tail -4 /data/work/qualgate/$TAG.det
