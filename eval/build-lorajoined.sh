#!/bin/bash
# bin-lorajoined: loop-migrate P0 — a joined run keeps a loop bundle's adapter on the members that
# have one instead of refusing the whole run (src/model/core.rs lmm_joined_run / lmm_joined_base /
# lora_joined). Same recipe and same target dir as eval/build-wallpipe.sh, so the tree differs from
# that build by this patch alone; the arm is the runtime switch LEGION_DEBUG_LORA_JOINED=0|1.
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-tier-target-p9
cd /data/work/legion-src-tier || exit 9
LOG=/data/work/legion/build-lorajoined.log
: > "$LOG"
echo "BUILDBEGIN $(date +%T) tree=$(git rev-parse --short HEAD)" >> "$LOG"
nice -n 19 cargo build --release --features cuda -j 12 >> "$LOG" 2>&1
RC=$?
if [ $RC -eq 0 ]; then
  install -m 755 /data/work/legion-tier-target-p9/release/legion /data/work/legion/bin-lorajoined
  sha256sum /data/work/legion/bin-lorajoined > /data/work/legion/bin-lorajoined.sha
  git rev-parse HEAD > /data/work/legion/bin-lorajoined.head
  echo "BUILDBINARY $(sha256sum /data/work/legion/bin-lorajoined | cut -c1-16)" >> "$LOG"
fi
echo "BUILDDONE rc=$RC $(date +%T)" >> "$LOG"
