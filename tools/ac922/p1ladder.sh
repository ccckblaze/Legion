#!/bin/bash
# 49.5 ladder on a clean window: short C=1/C=4/C=8, then 32K/96K/full-window at C=4.
#
# usage: p1ladder.sh <port> <log>   (run it on the box, after the three net-window conditions in
# the action path: production engine stopped, this boot on a non-production port, this boot bound
# to 127.0.0.1 via LEGION_HOST_BIND)
#
# Every arm prints one JSON line; the script then flags `other`, which is the count of `request
# done` lines in the window that are not the fixture's. On 2026-12-03 an arm with other=3 produced
# "agg 14.8" from one of four streams while three strangers' 53K-token requests queued in the same
# budget - a number that looks like a mechanism and is really a contaminated window. Treat any
# other!=0 arm as void rather than as a measurement.
#
# Two passes per arm: pass 1 warms expert residency and (through the shared conv-tier) the prefix
# cache, so `cold` in pass 1 is not guaranteed. Read the per-arm cold/warm fields, not the label.
set -uo pipefail
export LB_API_KEY="${LB_API_KEY:?set LB_API_KEY}"
T=$(dirname "$0")/aggbench.py
PORT=${1:?usage: p1ladder.sh <port> <log>}
LOG=${2:?usage: p1ladder.sh <port> <log>}
a(){ for k in $(seq 1 "$5"); do printf "[%s] " "$(date +%T)"; out=$(timeout 4200 python3 "$T" "$1-k$k" "$2" "$3" "$4" "$PORT" "$LOG"); echo "$out"; case "$out" in *'"other": 0'*) ;; *) echo "   !! foreign requests in this window - arm is void";; esac; sleep 2; done; }
a s8c1   1 8192  2048 2
a s8c4   4 8192  2048 3
a s8c8   8 8192  2048 2
a d32c4  4 32768 2048 2
a d96c4  4 98304 2048 2
a fullc4 4 260076 2048 2
python3 "$(dirname "$0")/prodbill.py" "$LOG" | sed -n "/windows:/,/mean streams/p"
echo P1LADDER-DONE
