#!/bin/bash
# ct-upgrade.sh [--apply] [NAME=VALUE ...] [NEWBIN] [CARDS] - land the cold-tier fix on a lane.
#
# NAME=VALUE arguments become environment for the run, so LEGION_CAP=<GiB> rides along with
# --apply rather than needing a second remembered variable outside the command.
#
# Default is a dry run: it reports what it would do and touches nothing. The fix only takes effect
# at boot (the tier index and its signatures are built while loading), so this is a restart
# decision, and a restart decision deserves one reviewable command instead of five remembered ones.
#
# Order matters: the litter reclaim runs first because it is the one step possible while the
# engine is up (nothing references those blobs); the binary swap and the restart are one window.
# Rollback stays available: lane.env.bak-* and the old binary of record are both left untouched.
set -uo pipefail
D=/data/work/legion
APPLY=0
if [ "${1:-}" = "--apply" ]; then APPLY=1; shift; fi
# Assignments are legal arguments, in any order before the positionals. The dry run tells the
# operator to "set LEGION_CAP=<GiB> with --apply", and a hint that has to be copy-pasted must
# not be re-read as a binary path (which is what happened: the swap would have installed a file
# named `LEGION_CAP=752`, and `exit 2` was the only thing in its way).
while [ $# -gt 0 ] && printf '%s' "$1" | grep -qE '^[A-Za-z_][A-Za-z0-9_]*='; do
    export "${1%%=*}=${1#*=}"; shift
done
NEW=${1:-/data/work/legion-tier-target/release/legion}
CARDS=${2:-4}
LANE=$D/legion-lane.sh
KE=$(grep -m1 LEGION_EXTRA "$D/lane.env" | cut -d'"' -f2)
TIER=$(printf '%s' "$KE" | sed -n 's/.*--conv-disk \([^ ]*\).*/\1/p')
PORT=$(grep -m1 LEGION_PORT "$D/lane.env" | sed -n 's/.*=//p')
KEY=$(grep -m1 'LEGION_API_KEY' "$D/lane.env" | cut -d'"' -f2)
CUR=$(grep -m1 '^export LEGION_BIN=' "$D/lane.env" | cut -d= -f2-)

echo "=== conv-tier upgrade: cards=$CARDS port=${PORT:-8090} tier=${TIER:-?} ==="
echo "current bin : ${CUR:-none} ${CUR:+$(sha256sum "$CUR" 2>/dev/null | cut -c1-12)}"
echo "new bin     : $NEW $(sha256sum "$NEW" 2>/dev/null | cut -c1-12)"
[ -n "$TIER" ] || { echo "no --conv-disk in LEGION_EXTRA: nothing to upgrade"; exit 2; }
[ -x "$NEW" ] || { echo "new bin missing or not executable"; exit 2; }

# 1) the reclaim, reported against the index, so nobody is surprised by what --apply deletes
if [ -d "$TIER" ]; then
    echo "--- tier: du=$(du -sh "$TIER" 2>/dev/null | cut -f1)  data=$(df -h /data | awk 'NR==2{print $4 " free, " $5 " used"}')"
    SW=$(python3 "$D/eval/ct-sweep.py" "$TIER" | head -1)
    echo "$SW"
    # The cap is a wall around the directory, and this binary finally puts the state sidecars
    # behind it. So the boot's own seed can already exceed a cap chosen while states were invisible
    # - and `trim` answers that with one LRU burst, which is the oldest (deepest, most valuable)
    # revives going first. Compare before restarting, not after.
    ATT=$(printf '%s' "$SW" | sed -n 's/.*attested=[0-9]* \([0-9.]*\)G.*/\1/p')
    CAP=$(printf '%s' "$KE" | sed -n 's/.*--conv-disk-gib \([0-9]*\).*/\1/p')
    if [ -n "$ATT" ] && [ -n "$CAP" ]; then
        OVER=$(python3 -c "print('%.1f' % (max(0.0, $ATT - $CAP)))")
        echo "cap check : attested ${ATT}G against --conv-disk-gib ${CAP}G -> over by ${OVER}G"
        if [ "$OVER" != "0.0" ]; then
            echo "  the first flush after boot will LRU-evict about ${OVER}G of cold tier to meet the wall."
            echo "  to keep it instead, raise the wall in this same window (disk free allows it):"
            echo "    bash $D/eval/ct-upgrade.sh --apply LEGION_CAP=$(( ${ATT%.*} + 64 )) $NEW $CARDS"
            [ "$APPLY" = 1 ] && [ -z "${LEGION_CAP:-}" ] && \
                echo "  !! APPLY WITHOUT LEGION_CAP: those ${OVER}G of deepest revives go on the first flush."
        fi
    fi
    if [ "$APPLY" = 1 ]; then
        echo "APPLY: reclaiming litter (age-guarded 30 min, so in-flight dumps are safe)"
        python3 "$D/eval/ct-sweep.py" "$TIER" --apply | head -1
        if [ -n "${LEGION_CAP:-}" ]; then
            sed -i "s#--conv-disk-gib [0-9]*#--conv-disk-gib $LEGION_CAP#" "$D/lane.env"
            echo "cap: --conv-disk-gib -> $LEGION_CAP ($(grep -m1 -o '\-\-conv-disk-gib [0-9]*' "$D/lane.env"))"
        fi
    else
        echo "DRY: the line above is what --apply would unlink; add --apply at the restart window"
    fi
fi

# 2) the swap
if [ "$APPLY" != 1 ]; then
    echo "--- would: install $NEW as $D/bin-ctfix, point lane.env at it, restart the $CARDS-card lane"
    echo "--- would: then eval/ct-integrity.sh's claims become visible on the boot line, and gate.sh 4 runs"
    echo "DRY RUN - nothing changed"
    exit 0
fi
install -m 755 "$NEW" "$D/bin-ctfix"
cp -a "$D/lane.env" "$D/lane.env.bak-$(date +%s)"
sed -i "s#^export LEGION_BIN=.*#export LEGION_BIN=$D/bin-ctfix#" "$D/lane.env"
echo "lane.env now: $(grep -m1 '^export LEGION_BIN=' "$D/lane.env")"
bash "$LANE" "$CARDS" restart || { echo "RESTART FAILED"; exit 1; }

# 3) what the new index actually sees, before anything else is judged
LOG=$(ls -t "$D"/logs/legion-$CARDS-*.log | head -1)
echo "log: $LOG"
grep -a "conv tier: live" "$LOG" | tail -1 | cut -c1-230
echo "refusals this boot: $(grep -ac 'conv tier: hydrate block' "$LOG")  (must be 0)"
curl -s -m 8 -H "x-api-key: $KEY" "http://127.0.0.1:${PORT:-8090}/health" \
    | python3 -c 'import sys,json; d=json.load(sys.stdin).get("conv_tier") or {}; print("counters:", {k: d.get(k) for k in ("walks","revive_aborts","blobs_mismatch","upload_fails","blobs_stranded")})' 2>/dev/null
echo "then: bash $D/eval/gate.sh $CARDS ctfix-boot"
