#!/bin/bash
# runtests-tier.sh - the unit tests for the tier tree, so a patch to the admission loop is not
# judged by eye. No cards: `cargo test` for this crate runs the engine's Rust tests (the CUDA
# kernels are only exercised by the serve smoke), and it shares the release target dir with
# build-tick1212.sh, which is why it is started only after a build has finished.
#
# Run it detached:  setsid nohup tools/ac922/runtests-tier.sh >/dev/null 2>&1 </dev/null &
# Read it after:    tail -40 /data/work/legion/logs/tier-tests.log
#
# `JOBS` bounds the build's parallelism and `NICE` its priority, because a lane under live traffic
# shares the sockets' memory bandwidth with this compile: a 24-way `cargo test` is enough to move
# a decode-rate reading. The quiet default is what to run while someone is measuring.
set -u
source /opt/rh/gcc-toolset-12/enable
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
export CFLAGS="-mcpu=power9 -mtune=power9" CXXFLAGS="-mcpu=power9 -mtune=power9"
export RUSTFLAGS="-C target-cpu=pwr9"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/data/work/legion-tier-target}
JOBS=${JOBS:-8}
NICE=${NICE:-19}
LOG=/data/work/legion/logs/tier-tests.log
PID=/data/work/legion/eval/tier-tests.pid
cd /data/work/legion-src-tier || exit 9
echo $$ > "$PID"
echo "##### test $(git rev-parse --short HEAD) $(date +%F/%T)" > "$LOG"
echo "jobs=$JOBS nice=$NICE $(nproc) cores" >> "$LOG"
nice -n "$NICE" cargo test --release --features cuda -j "$JOBS" >> "$LOG" 2>&1
echo "TEST-RC=$? $(date +%T)" >> "$LOG"
mv -f "$PID" "$PID.done" 2>/dev/null
