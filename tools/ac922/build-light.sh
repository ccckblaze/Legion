#!/bin/bash
# Build this tree (light-admit) into /data/work/legion/bin-<name> with its own target dir.
set -uo pipefail
NAME=${1:?usage: build-light.sh <name> [note]}
NOTE=${2:-}
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70 CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CARGO_TARGET_DIR=/data/work/legion-light-target
cd /data/work/legion-src-light || exit 9
LOG=/data/work/legion/build-$NAME.log
SRC=$(git rev-parse HEAD)
: > "$LOG"
echo "##### build $SRC $NOTE $(date +%F/%T)" >> "$LOG"
ionice -c3 nice -n19 cargo build --release --features cuda -j 10 >> "$LOG" 2>&1
rc=$?
echo "BUILD-EXIT rc=$rc $(date +%T)" >> "$LOG"
[ "$rc" = 0 ] || { tail -25 "$LOG"; exit "$rc"; }
install -m 755 /data/work/legion-light-target/release/legion "/data/work/legion/bin-$NAME"
sha256sum "/data/work/legion/bin-$NAME" | cut -d" " -f1 > "/data/work/legion/bin-$NAME.sha"
echo "$SRC" > "/data/work/legion/bin-$NAME.head"
echo "INSTALLED bin-$NAME $(cat /data/work/legion/bin-$NAME.sha) head $SRC $(date +%T)" | tee -a "$LOG"
