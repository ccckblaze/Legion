#!/bin/bash
# bin-loopq4: the flash-next NVFP4 + loop binary, from /data/work/legion-src-loop (the Mac tree's
# mirror). Same recipe as the production build: gcc-toolset-12, CUDA 12.4 sm_70, -mcpu=power9.
# Installs to bin-loopq4.new so a boot can pick it up deliberately, never over bin-<name> in place.
set -u
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=${LOOP_TARGET:-/data/work/legion-loop-target}
LOG=${LOOP_BUILD_LOG:-/data/work/legion/build-loop.log}
BIN=${LOOP_BIN_OUT:-/data/work/legion/bin-loopq4.new}
cd /data/work/legion-src-loop || exit 9
echo "##### build $(date +%F/%T) tree=$(pwd)" | tee -a "$LOG"
nice -n 15 cargo build --release --features cuda -j 10 >>"$LOG" 2>&1
RC=$?
if [ $RC -eq 0 ]; then
  cp -f "$CARGO_TARGET_DIR/release/legion" "$BIN"
  echo "INSTALLED sha=$(sha256sum "$BIN" | cut -d' ' -f1) $(date +%T)" | tee -a "$LOG"
fi
echo "BUILD-RC=$RC $(date +%T)" | tee -a "$LOG"
