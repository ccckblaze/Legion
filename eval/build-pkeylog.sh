#!/bin/bash
# bin-pkeylog: the production binary (52b779a) plus the logprobs-unsupported fix (955498b).
set -u
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-bump-target
LOG=/data/work/legion/build-pkeylog.log
cd /data/work/legion-src || exit 9
echo "##### build $(git rev-parse --short HEAD) $(date +%F/%T)" | tee -a "$LOG"
nice -n 15 cargo build --release --features cuda -j 10 >>"$LOG" 2>&1
RC=$?
if [ $RC -eq 0 ]; then
  cp -f /data/work/legion-bump-target/release/legion /data/work/legion/bin-pkeylog.new
  sha=$(sha256sum /data/work/legion/bin-pkeylog.new | cut -d" " -f1)
  echo "INSTALLED sha=$sha head=$(git rev-parse --short HEAD) $(date +%T)" | tee -a "$LOG"
fi
echo "BUILD-RC=$RC $(date +%T)" | tee -a "$LOG"
