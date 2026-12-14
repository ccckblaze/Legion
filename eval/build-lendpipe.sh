#!/bin/bash
# bin-lendpipe: #60.24 form A - LEGION_PIPE_ALLOW_LEND (+_FILE) runs pipelined rounds while the
# expert cache is lent. Default off = the schedule production ships on.
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-tier-target-p9
cd /data/work/legion-src-tier || exit 9
LOG=/data/work/legion/logs/build-lendpipe.log
echo "LENDPIPE-START $(date +%T) tree=$(git rev-parse --short HEAD)" | tee -a "$LOG"
nice -n 19 cargo check --release --features cuda -j 16 >> "$LOG" 2>&1
CHK=$?
echo "CHECK-RC=$CHK $(date +%T)" | tee -a "$LOG"
if [ $CHK -ne 0 ]; then exit $CHK; fi
nice -n 19 cargo build --release --features cuda -j 16 >> "$LOG" 2>&1
RC=$?
if [ $RC -eq 0 ]; then
  cp -f /data/work/legion-tier-target-p9/release/legion /data/work/legion/bin-lendpipe.new
  sha256sum /data/work/legion/bin-lendpipe.new | tee -a "$LOG"
fi
echo "LENDPIPE-RC=$RC $(date +%T)" | tee -a "$LOG"
