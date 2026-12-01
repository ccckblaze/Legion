#!/bin/bash
# ct-stamp.sh - build the cold-tier binary of record and write its provenance next to it.
#
# A binary swap on this machine has to answer "which tree, which toolchain, which bytes" without
# anyone remembering: lane.env only names a path, and the last four incidents were all traceable to
# a binary whose source could no longer be named. So the artifact is installed together with a stamp,
# and `legion-lane.sh status` / gate.sh can show both.
set -uo pipefail
SRC=${SRC:-/data/work/legion-src-tier}
D=${LEGION_DIR:-/data/work/legion}
OUT=${OUT:-$D/bin-ctfix}
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/data/work/legion-tier-target}
LOG=/data/work/legion/logs/ct-stamp.log
MARK=/data/work/legion/logs/ct-stamp.done
for TS in 12 13 14 15; do
    [ -f "/opt/rh/gcc-toolset-$TS/enable" ] && { source "/opt/rh/gcc-toolset-$TS/enable"; break; }
done
export PATH=/opt/rust/bin:/usr/local/cuda-12.4/bin:$PATH
export CUDACXX=/usr/local/cuda-12.4/bin/nvcc CMAKE_CUDA_ARCHITECTURES=70
export CC=gcc CXX=g++ CUDAHOSTCXX=g++
rm -f "$MARK"
cd "$SRC" || { echo NO-SRC >"$MARK"; exit 1; }
echo "=== stamp build $(date -Is) HEAD=$(git rev-parse --short HEAD) gcc=$(gcc -dumpversion) ===" >>"$LOG"
nice -n 15 cargo build --release --features cuda -j 40 >>"$LOG" 2>&1
rc=$?
if [ $rc -ne 0 ]; then echo "BUILD-FAIL rc=$rc" >"$MARK"; exit $rc; fi
install -m 755 "$CARGO_TARGET_DIR/release/legion" "$OUT"
{
    echo "path=$OUT"
    echo "sha256=$(sha256sum "$OUT" | cut -d' ' -f1)"
    echo "head=$(git rev-parse HEAD)"
    echo "branch=$(git rev-parse --abbrev-ref HEAD)"
    echo "describe=$(git describe --always --dirty 2>/dev/null)"
    echo "gcc=$(gcc -dumpversion)"
    echo "nvcc=$("$CUDACXX" --version | awk '/release/{print $NF}')"
    echo "built=$(date -Is)"
    # `legion --version` is baked by build.rs, which does not watch .git, so the banner can name an
    # older commit than the tree that produced these bytes. Record what the artifact itself claims and
    # whether it disagrees with `head=`: silently trusting a stale banner has already mis-attributed a
    # gate run (AC922, 2026-12-01), and a stamp that admits its own limit is worth more than a clean one.
    BANNER=$("$OUT" --version 2>&1 | head -1)
    BHASH=$(sed -n 's/.*0\.1\.0 (\([0-9a-f]\{7\}\).*/\1/p' <<<"$BANNER")
    SHORT=$(git rev-parse --short HEAD)
    echo "banner=$BANNER"
    if [ -n "$BHASH" ] && [ "$BHASH" != "$SHORT" ]; then
        echo "banner-head=$BHASH MISMATCHES built-from=$SHORT - the version string is stale, trust sha256"
    else
        echo "banner-head=${BHASH:-unknown} agrees with built-from=$SHORT"
    fi
} >"$OUT.stamp"
echo "=== stamped $(date -Is) $(cut -c1-12 <<<"$(sha256sum "$OUT")") ===" >>"$LOG"
echo "PASS $(basename "$OUT") $(head -2 "$OUT.stamp" | tr '\n' ' ')" >"$MARK"
