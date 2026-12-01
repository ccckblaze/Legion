#!/bin/bash
# ct-test.sh - the scoped unit run for the cold-tier fix (build already done by ct-rebuild.sh).
# Detached by the caller: setsid nohup ./ct-test.sh. Marker file so nobody polls a live process.
set -uo pipefail
export CARGO_TARGET_DIR=/data/work/legion-tier-target
LOG=/data/work/legion/logs/ct-test.log
MARK=/data/work/legion/logs/ct-test.done
for TS in 12 13 14 15; do
    [ -f "/opt/rh/gcc-toolset-$TS/enable" ] && { source "/opt/rh/gcc-toolset-$TS/enable"; break; }
done
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
rm -f "$MARK"
cd /data/work/legion-src-tier || { echo NO-SRC >"$MARK"; exit 1; }
echo "=== conv_tier unit tests $(date -Is) HEAD=$(git rev-parse --short HEAD) ===" >>"$LOG"
nice -n 15 cargo test --release --features cuda -j 40 --lib conv_tier >>"$LOG" 2>&1
rc=$?
echo "=== rc=$rc $(date -Is) ===" >>"$LOG"
if [ $rc -eq 0 ]; then echo "PASS" >"$MARK"; else echo "FAIL rc=$rc" >"$MARK"; fi
