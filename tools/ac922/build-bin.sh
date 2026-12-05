#!/bin/bash
# Build the tree's HEAD into /data/work/legion/bin-<name>, with the sha and head the arms quote.
#
#   tools/ac922/build-bin.sh admitbill "the admission-floor instrument"
#
# One recipe for every A/B binary (build-fold, build-shapestat and friends were copies that drifted):
# gcc-toolset-12 for the C++ the CUDA headers want, sm_70 only, the shared target dir so an
# incremental build reuses the ~10 min of dependencies, and `ionice -c3 nice -n19` because this box
# builds next to a lane that is answering traffic. Build log at /data/work/legion/build-<name>.log;
# on success bin-<name>{,.sha,.head}. Do not run one while a paired measurement is in flight -
# nvcc is a memory-bandwidth neighbour, and the boot-to-boot drift it adds is the thing being measured.
set -uo pipefail
NAME=${1:?usage: build-bin.sh <name> [note]}
NOTE=${2:-}
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70 CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CARGO_TARGET_DIR=/data/work/legion-tier-target
cd /data/work/legion-src-tier || exit 9
LOG=/data/work/legion/build-$NAME.log
SRC=$(git rev-parse HEAD)
: > "$LOG"
echo "##### build $SRC $NOTE $(date +%F/%T)" >> "$LOG"
ionice -c3 nice -n19 cargo build --release --features cuda -j 10 >> "$LOG" 2>&1
rc=$?
echo "BUILD-EXIT rc=$rc $(date +%T)" >> "$LOG"
[ "$rc" = 0 ] || { tail -25 "$LOG"; exit "$rc"; }
install -m 755 /data/work/legion-tier-target/release/legion "/data/work/legion/bin-$NAME"
sha256sum "/data/work/legion/bin-$NAME" | cut -d" " -f1 > "/data/work/legion/bin-$NAME.sha"
echo "$SRC" > "/data/work/legion/bin-$NAME.head"
echo "INSTALLED bin-$NAME $(cat /data/work/legion/bin-$NAME.sha) head $SRC $(date +%T)"
