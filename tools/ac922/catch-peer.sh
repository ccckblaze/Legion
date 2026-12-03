#!/bin/bash
# Name every process that holds a connection to a lane, so a foreign request is attributable.
#
# usage: catch-peer.sh <port> [seconds] [outfile]
#
# A ladder can tell that a window was shared (`other` in aggbench, `foreign` in ladder-audit) but it
# can only guess at who did it. On a box where every ssh session runs as root from the same egress,
# guessing is not enough: on 2026-12-03 a boot bound to 127.0.0.1:8123 - a port nobody had been
# told - still took four requests that were not the fixture's (prompt 13345, completion 2048, one a
# minute). The peer socket of a local connection carries the client pid, so sampling at sub-second
# resolution while the ladder runs names the caller, and the arms around it can be voided by
# evidence instead of by suspicion.
set -uo pipefail
PORT=${1:?usage: catch-peer.sh <port> [seconds] [outfile]}
SECS=${2:-1200}
OUT=${3:-/data/work/peers-$PORT.txt}
END=$(( $(date +%s) + SECS ))
: > "$OUT"
while [ $(date +%s) -lt $END ]; do
  ss -tnp state established "( dport = :$PORT )" 2>/dev/null |
    awk 'NR>1{ if (match($0,/pid=[0-9]+/)) print substr($0,RSTART+4,RLENGTH-4) }' | sort -u |
  while read -r p; do
    [ -n "$p" ] || continue
    sig=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | cut -c1-160)
    grep -qxF "$p|$sig" "$OUT" 2>/dev/null || { echo "$p|$sig" >> "$OUT"; echo "$(date +%T) pid=$p $sig" >> "$OUT.meta"; }
  done
  sleep 0.2
done
