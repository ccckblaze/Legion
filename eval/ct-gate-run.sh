#!/bin/bash
# ct-gate-run.sh [BIN] [CARDS] - detached wrapper for the conv-tier integrity gate.
# Long enough (two boots) that it must not live in an interactive ssh session; short enough that a
# marker file beats polling. The status is captured into a variable first: `echo rc=$?` immediately
# after a redirect reports the echo's own status, which is 0, and a gate that always reports 0 is
# worse than no gate.
set -uo pipefail
D=${LEGION_DIR:-/data/work/legion}
BIN=${1:-/data/work/legion/bin-ctfix}
CARDS=${2:-2}
LOG=$D/logs/ct-gate.log
MARK=$D/logs/ct-gate.done
rm -f "$LOG" "$MARK"
bash "$D/eval/ct-integrity.sh" "$BIN" "$CARDS" >"$LOG" 2>&1
rc=$?
echo "GATE-END $(date -Is) rc=$rc" >>"$LOG"
echo "rc=$rc" >"$MARK"
