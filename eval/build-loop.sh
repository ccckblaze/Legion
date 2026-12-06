#!/bin/bash
# bin-q4loop: the loop-adapted q4 binary, from /data/work/legion-src-q4.
set -u
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-q4-target
LOG=/data/work/legion/build-q4loop.log
cd /data/work/legion-src-q4 || exit 9
echo "##### build $(git rev-parse HEAD) $(date +%F/%T)" | tee -a "$LOG"
nice -n 15 cargo build --release --features cuda -j 10 >>"$LOG" 2>&1
RC=$?
if [ $RC -eq 0 ]; then
  cp -f /data/work/legion-q4-target/release/legion /data/work/legion/bin-q4loop.new
  sha=$(sha256sum /data/work/legion/bin-q4loop.new | cut -d" " -f1)
  echo "INSTALLED sha=$sha head=$(git rev-parse HEAD) $(date +%T)" | tee -a "$LOG"
fi
echo "BUILD-RC=$RC $(date +%T)" | tee -a "$LOG"
