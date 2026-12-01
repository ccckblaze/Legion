#!/bin/bash
# ct-rebuild.sh - incremental build + conv_tier unit tests for the merged cold-tier fix.
# Runs detached (setsid nohup); leaves a terminal marker so the caller never polls a live process.
set -uo pipefail
SRC=/data/work/legion-src-tier
export CARGO_TARGET_DIR=/data/work/legion-tier-target
LOG=/data/work/legion/logs/ct-rebuild.log
MARK=/data/work/legion/logs/ct-rebuild.done
export PATH=/usr/local/cuda-12.4/bin:$PATH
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
echo "=== tests start $(date -Is) ===" >>"$LOG"
nice -n 15 cargo test --release --features cuda -j 40 conv_tier >>"$LOG" 2>&1
test_rc=$?
echo "=== tests rc=$test_rc $(date -Is) ===" >>"$LOG"
if [ $test_rc -ne 0 ]; then
  echo "TEST-FAIL rc=$test_rc" >"$MARK"
  exit $test_rc
fi
echo "PASS bin=$BIN head=$(git rev-parse --short HEAD)" >"$MARK"
