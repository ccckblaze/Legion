#!/bin/bash
# Sync the Mac loop working tree to the server and `cargo check` it there (the Linux-only APIs
# mean the check cannot run on the Mac). Fast: incremental, no codegen.
set -u
SRC=/Users/steven/Projects/LLM/Legion
DST=ac922:/data/work/legion-src-q4
rsync -az --delete "$SRC/src/" "$DST/src/" || exit 9
rsync -az "$SRC/tests/data/q4loop/" "$DST/tests/data/q4loop/" || exit 9
rsync -az "$SRC/eval/loop-check.sh" "$SRC/eval/build-loop.sh" "$DST/eval/" 2>/dev/null
ssh ac922 'source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=/data/work/legion-q4-target
cd /data/work/legion-src-q4 || exit 9
echo "CHECK-START $(date +%T)"
mkdir -p /data/work/logs
cargo check --release --features cuda 2>&1 2>&1 | tee /data/work/logs/loop-check.txt | grep -E "^(error|warning: unused)" | head -60
echo "CHECK-RC=${PIPESTATUS[0]} $(date +%T)"'
