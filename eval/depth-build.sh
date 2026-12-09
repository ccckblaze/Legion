#!/bin/bash
# depth-build.sh - build the #1252 candidate and run the depth policy's own tests.
#
# ct-rebuild.sh is the full-lane build (-j 40); this one is for a build taken while production is
# serving, so it is capped to 16 jobs at nice 19 - a link of one crate either way, and the box's
# C2C bandwidth belongs to the decode windows while the user is live.
set -uo pipefail
SRC=/data/work/legion-src-tier
export CARGO_TARGET_DIR=/data/work/legion-tier-target
LOG=/data/work/legion/logs/depth-build.log
MARK=/data/work/legion/logs/depth-build.done
for TS in 12 13 14 15; do
    [ -f "/opt/rh/gcc-toolset-$TS/enable" ] && { source "/opt/rh/gcc-toolset-$TS/enable"; break; }
done
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc
export CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
rm -f "$MARK"
cd "$SRC" || { echo "NO-SRC" >"$MARK"; exit 1; }
echo "=== depth build start $(date -Is) HEAD=$(git rev-parse --short HEAD) ===" >>"$LOG"
nice -n 19 cargo build --release --features cuda -j 16 >>"$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "BUILD-FAIL rc=$rc" >"$MARK"; echo "=== build rc=$rc $(date -Is) ===" >>"$LOG"; exit $rc; fi
BIN=$CARGO_TARGET_DIR/release/legion
SHA=$(sha256sum "$BIN" | cut -c1-12)
echo "=== build ok $(date -Is) sha=$SHA ===" >>"$LOG"
nice -n 19 cargo test --release --features cuda -j 16 --lib spec::depth >>"$LOG" 2>&1
trc=$?
echo "=== depth tests rc=$trc $(date -Is) ===" >>"$LOG"
[ $trc -ne 0 ] && { echo "TESTS-FAIL rc=$trc sha=$SHA" >"$MARK"; exit $trc; }
echo "PASS bin=$BIN head=$(git rev-parse --short HEAD) sha=$SHA" >"$MARK"
