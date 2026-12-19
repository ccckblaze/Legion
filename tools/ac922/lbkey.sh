#!/bin/bash
# lbkey.sh - where a lane tool gets its API key: the untracked lane.env on the box, never a literal
# in this repository. `grep -rlE 'sk-lm-[A-Za-z0-9:_-]+' $(git rev-parse --show-toplevel)` must stay
# empty; a committed credential is readable by whoever can read the repo, and these branches are a
# public fork (2026-12-13: 20 files carried the live production key into `origin loop-mtp`).
#
# usage:  . tools/ac922/lbkey.sh; export LB_API_KEY="$(lbkey)"
#         tools/ac922/lbkey.sh --check     # fail if any tracked file holds a key literal
: "${LEGION_LANE_ENV:=/data/work/legion/lane.env}"
KRX='sk-lm-[A-Za-z0-9:_-]\{20,\}'

lbkey() {
    [ "${LB_API_KEY:-}" != "" ] && { printf '%s\n' "$LB_API_KEY"; return 0; }
    grep -oE 'sk-lm-[A-Za-z0-9:_-]+' "${1:-$LEGION_LANE_ENV}" 2>/dev/null | head -1
}

if [ "${1:-}" = "--check" ]; then
    hits=$(cd "$(dirname "$0")/../.." && git grep -lE 'sk-lm-[A-Za-z0-9:_-]{8,}' -- . 2>/dev/null)
    if [ -n "$hits" ]; then
        echo "LBKEY-CHECK-FAIL tracked files holding a key literal:"; echo "$hits"; exit 1
    fi
    echo "LBKEY-CHECK-OK no key literal in tracked files"
fi
