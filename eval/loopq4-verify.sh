#!/bin/bash
# One shot for the GGUF loop route: type-check what the route touches, run the loader's own unit
# tests, then build the release binary. The tree's integration tests (tests/*.rs) are behind the
# engine's signatures and are not this route's contract, so the check is lib+bins only.
set -u
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=${LOOP_TARGET:-/data/work/legion-loop-target}
LOG=${LOOP_VERIFY_LOG:-/data/work/legion/verify-loop.log}
cd /data/work/legion-src-loop || exit 9
echo "##### verify $(date +%F/%T)" >>"$LOG"
nice -n 15 cargo check --release --features cuda --lib --bins >>"$LOG" 2>&1
RC_CHECK=$?
echo "CHECK-RC=$RC_CHECK $(date +%T)" >>"$LOG"
nice -n 15 cargo test --release --features cuda --lib loopq4 -- --nocapture >>"$LOG" 2>&1
RC_TEST=$?
echo "TEST-RC=$RC_TEST $(date +%T)" >>"$LOG"
# The gate is the two return codes, not a grep over the log's tail: a long test output pushes
# `CHECK-RC=0` past the window, and a build that then silently does not run looks like a hang.
if [ $RC_CHECK -eq 0 ] && [ $RC_TEST -eq 0 ]; then
  nice -n 15 cargo build --release --features cuda -j 10 >>"$LOG" 2>&1
  RC=$?
  if [ $RC -eq 0 ]; then
    cp -f "$CARGO_TARGET_DIR/release/legion" "${LOOP_BIN_OUT:-/data/work/legion/bin-loopq4.new}"
    echo "INSTALLED sha=$(sha256sum "${LOOP_BIN_OUT:-/data/work/legion/bin-loopq4.new}" | cut -d' ' -f1) $(date +%T)" >>"$LOG"
  fi
  echo "BUILD-RC=$RC $(date +%T)" >>"$LOG"
else
  echo "BUILD-SKIPPED check=$RC_CHECK test=$RC_TEST $(date +%T)" >>"$LOG"
fi
echo "VERIFY-DONE $(date +%T)" >>"$LOG"
