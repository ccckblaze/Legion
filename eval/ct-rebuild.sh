#!/bin/bash
# ct-rebuild.sh - incremental build + conv_tier unit tests for the merged cold-tier fix.
# Runs detached (setsid nohup); leaves a terminal marker so the caller never polls a live process.
set -uo pipefail
SRC=/data/work/legion-src-tier
export CARGO_TARGET_DIR=/data/work/legion-tier-target
LOG=/data/work/legion/logs/ct-rebuild.log
MARK=/data/work/legion/logs/ct-rebuild.done
# The ggml C side is not buildable with RHEL-8 base gcc: `__builtin_vec_lxvl` (a POWER10 builtin
# ggml guards for its own arch detection) is rejected by 8.5, and ops.cpp then takes an internal
# compiler error. The AC922 build needs gcc-toolset-12+ (`docs/ac922.md`); without `enable` here
# a detached rebuild dies in the build script while every Rust source is fine.
for TS in 12 13 14 15; do
    [ -f "/opt/rh/gcc-toolset-$TS/enable" ] && { source "/opt/rh/gcc-toolset-$TS/enable"; break; }
done
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc
export CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
echo "=== env gcc=$(gcc -dumpversion) cargo=$(command -v cargo) ===" >>"$LOG"
rm -f "$MARK"
cd "$SRC" || { echo "NO-SRC" >"$MARK"; exit 1; }
echo "=== rebuild start $(date -Is) HEAD=$(git rev-parse --short HEAD) ===" >>"$LOG"
nice -n 15 cargo build --release --features cuda -j 40 >>"$LOG" 2>&1
build_rc=$?
echo "=== build rc=$build_rc $(date -Is) ===" >>"$LOG"
if [ $build_rc -ne 0 ]; then
  echo "BUILD-FAIL rc=$build_rc" >"$MARK"
  exit $build_rc
fi
BIN=$CARGO_TARGET_DIR/release/legion
sha256sum "$BIN" | cut -c1-12 | xargs echo "bin sha:" >>"$LOG"
# `--lib` is not a shortcut: `tests/residency.rs` has not compiled on this line since 18ac15b
# (11-30) moved `ExpertResidency::new`'s closure arguments, and cargo builds every test target
# before it filters by name, so an unrelated pre-existing break would hide the unit tests here.
echo "=== tests start $(date -Is) ===" >>"$LOG"
nice -n 15 cargo test --release --features cuda -j 40 --lib conv_tier >>"$LOG" 2>&1
test_rc=$?
echo "=== tests rc=$test_rc $(date -Is) ===" >>"$LOG"
if [ $test_rc -ne 0 ]; then
  echo "TEST-FAIL rc=$test_rc" >"$MARK"
  exit $test_rc
fi
echo "PASS bin=$BIN head=$(git rev-parse --short HEAD)" >"$MARK"
