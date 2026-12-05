#!/bin/bash
# bin-ws: the wall-share branch of the same tree, same recipe as build-instr.sh, so the only
# difference from bin-instr.new is the patch under test (S68). Incremental on the same target dir.
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-tier-target-p9
cd /data/work/legion-src-tier || exit 9
BR=$(git rev-parse --abbrev-ref HEAD)
[ "$BR" = wall-share ] || git checkout -q wall-share || exit 9
# Bring the branch up to the main line first, so f10 differs from f8 by the patch alone
# (docs and eval scripts come along, and the merge is a no-op once they are equal).
git merge -q --no-edit bump-20261202d || echo "WSBUILD: merge of the main line conflicts, building the branch as is"
echo "WSBUILD-START $(date +%T) tree=$(git rev-parse --short HEAD)"
nice -n 19 cargo build --release --features cuda -j 12
RC=$?
if [ $RC -eq 0 ]; then
  cp -f /data/work/legion-tier-target-p9/release/legion /data/work/legion/bin-ws.new
  sha256sum /data/work/legion/bin-ws.new | tee /data/work/legion/bin-ws.new.sha
fi
git checkout -q bump-20261202d 2>/dev/null
echo "WSBUILD-RC=$RC $(date +%T)"
