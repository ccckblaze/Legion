#!/bin/bash
# bin-q4: the same tree as bin-ws.new plus the qwen4_moe arch alias - the Qwen4-35B-A3B boot.
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-tier-target-p9
LOG=/data/work/legion/f5/build-q4.log
cd /data/work/legion-src-tier || exit 9
echo "Q4BUILD-START $(date +%T) tree=$(git rev-parse --short HEAD)" | tee -a "$LOG"
nice -n 15 cargo build --release --features cuda -j 10 >>"$LOG" 2>&1
RC=$?
if [ $RC -eq 0 ]; then
  cp -f /data/work/legion-tier-target-p9/release/legion /data/work/legion/bin-q4.new
  sha256sum /data/work/legion/bin-q4.new | tee -a "$LOG" | tee /data/work/legion/bin-q4.new.sha
fi
echo "Q4BUILD-RC=$RC $(date +%T)" | tee -a "$LOG"
