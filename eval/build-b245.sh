#!/bin/bash
# bin-b245: loop-mtp bumped to upstream 07641b2e (#1245/#1267/#1223) + loop profile fix.
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-tier-target-p9
cd /data/work/legion-src-tier || exit 9
[ "$(git rev-parse --abbrev-ref HEAD)" = loop-mtp ] || exit 8
echo "B245-START $(date +%T) tree=$(git rev-parse --short HEAD)"
nice -n 19 cargo build --release --features cuda -j 12
RC=$?
if [ $RC -eq 0 ]; then
  cp -f /data/work/legion-tier-target-p9/release/legion /data/work/legion/bin-b245.new
  sha256sum /data/work/legion/bin-b245.new | tee /data/work/legion/bin-b245.new.sha
fi
echo "B245-RC=$RC $(date +%T)"
