#!/bin/bash
# bin-steady: 60.10s fix-a / 60.10t (4) --spec-steady-prices on the bin-coinit tree.
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-tier-target-p9
cd /data/work/legion-src-tier || exit 9
echo "STEADY-START $(date +%T) tree=$(git rev-parse --short HEAD)"
nice -n 19 cargo build --release --features cuda -j 12
RC=$?
if [ $RC -eq 0 ]; then
  cp -f /data/work/legion-tier-target-p9/release/legion /data/work/legion/bin-steady.new
  sha256sum /data/work/legion/bin-steady.new | tee /data/work/legion/bin-steady.new.sha
fi
echo "STEADY-RC=$RC $(date +%T)"
