#!/bin/bash
# b1221-needle.sh - NIAH anchor on the live bin-1221 lane (:8092). needledeep2 3 depths.
set -u
KEY="sk-lm-yV9kn5x2:dOoZ2z9WRL8F3K4mjZvP"
OUT=/data/work/legion-1221/f5
mkdir -p $OUT
export LB_URL=http://127.0.0.1:8092 AGG_URL=http://127.0.0.1:8092 LB_API_KEY=$KEY PROBE_KEY=$KEY
export AGG_MODEL=qwen3.8-flash-next-test FRACS=0.25,0.5,0.75 DTOK=64 AGG_HEADROOM=6500
export NIAH_RATIO=3.03224
cd /data/work/legion-1221/eval
timeout 21600 python3.11 -u ../needledeep2_dev.py b1221 262144 1 > $OUT/needle.txt 2>&1
echo "NEEDLE-RC=$?"
tail -12 $OUT/needle.txt
echo B1221-NEEDLE-DONE $(date -Is)
