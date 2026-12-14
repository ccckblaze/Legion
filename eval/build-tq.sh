#!/bin/bash
# bin-tq: the tier-tq branch ported onto the coinit tree (worktree /data/work/legion-wt-tq).
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-tier-target-p9
cd /data/work/legion-wt-tq || exit 9
echo "TQ-START $(date +%T) tree=$(git rev-parse --short HEAD)"
nice -n 19 cargo build --release --features cuda -j 12
RC=$?
if [ $RC -eq 0 ]; then
  cp -f /data/work/legion-tier-target-p9/release/legion /data/work/legion/bin-tq.new
  sha256sum /data/work/legion/bin-tq.new | tee /data/work/legion/bin-tq.new.sha
fi
echo "TQ-RC=$RC $(date +%T)"
