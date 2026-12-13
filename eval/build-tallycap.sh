#!/bin/bash
# bin-tallycap: residency - the long steps' GPU tally takes the same --expert-heat-pass-cap as the
# route-log path, so one expert is worth one slab read per step it served, whichever kind of step it
# was. src/ goes back to c8b7865 (the tree production's bin-coinit was built from) before the patch,
# so the only difference from what production runs is this patch: the four src commits between
# c8b7865 and HEAD (loop P0, the wall-budget groups arm, the choose_depth trace line,
# --spec-steady-prices) would each perturb a timing A/B.
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-tier-target-p9
cd /data/work/legion-src-tier || exit 9
LOG=/data/work/legion/build-tallycap.log
: > "$LOG"
echo "BUILDBEGIN $(date +%T) head=$(git rev-parse --short HEAD) src_vs_c8b7865=[$(git diff --shortstat c8b7865 -- src/)]" >> "$LOG"
nice -n 19 taskset -c 150-174 cargo build --release --features cuda -j 8 >> "$LOG" 2>&1
RC=$?
if [ $RC -eq 0 ]; then
  install -m 755 /data/work/legion-tier-target-p9/release/legion /data/work/legion/bin-tallycap
  sha256sum /data/work/legion/bin-tallycap > /data/work/legion/bin-tallycap.sha
  git rev-parse HEAD > /data/work/legion/bin-tallycap.head
  git diff --stat c8b7865 -- src/ > /data/work/legion/bin-tallycap.delta
  echo "BUILDBINARY $(sha256sum /data/work/legion/bin-tallycap | cut -c1-16)" >> "$LOG"
fi
echo "BUILDDONE rc=$RC $(date +%T)" >> "$LOG"
