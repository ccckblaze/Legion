#!/bin/bash
# ct-verify-boot.sh [CARDS] - prove, in one minute and read-only, that the cold-tier fix is live.
#
# Run immediately after a lane restart onto the fixed binary. Three claims, each with the shape
# that makes it checkable rather than plausible:
#   1. the binary is the tested one - the boot's own `conv tier: live` line carries a `stranded`
#      field, which the old binary never printed (the version banner is NOT usable: build.rs bakes
#      the hash without a rerun-if-changed on .git, so it lags the tree);
#   2. the poison entries are now accounting, not death - it must report them and log no hydrate
#      refusal (old boot: 8 refusals, the worst costing a 185536-token request 101.75 s);
#   3. the lane is healthy and the disk wall is now visible to the trimmer.
set -uo pipefail
C=${1:-4}
D=/data/work/legion
L=$(ls -t "$D"/logs/legion-$C-*.log | head -1)
[ -n "$L" ] || { echo "VERIFY-FAIL no log for $C cards"; exit 1; }
. "$D/lane.env"
KEY=${LEGION_API_KEY:-}
echo "LOG $(basename "$L") started $(head -1 "$L" | cut -c1-32)"

# 1) binary provenance, from behaviour rather than from a banner
LIVE=$(grep -a -m1 "conv tier: live" "$L")
echo "BOOTLINE ${LIVE#*INFO }"
case "$LIVE" in
    *stranded*) echo "PASS binary reports stranded (the fixed boot line)";;
    *) echo "FAIL binary predates the fix - this boot is not the tested one"; exit 1;;
esac
STR=$(printf '%s' "$LIVE" | sed -n 's/.* \([0-9]*\) stranded.*/\1/p')
echo "STRANDED $STR (prod expectation: 13 poisoned entries; 0 also acceptable if a sweep ran first)"
GIB=$(printf '%s' "$LIVE" | sed -n 's/.*states \([0-9.]*\) GiB.*/\1/p')
CAP=$(printf '%s' "${LEGION_EXTRA:-}" | sed -n 's/.*--conv-disk-gib \([0-9]*\).*/\1/p')
echo "WALL attested ${GIB:-?} GiB against --conv-disk-gib ${CAP:-?}G"
python3 -c "import sys; sys.exit(0 if float('${GIB:-0}') <= float('${CAP:-1e9}') else 1)" \
    && echo "PASS tier attested inside the wall" \
    || echo "FAIL still over the wall: the first flush drops the deepest revives (raise the cap or sweep)"

# 2) the lethal path is gone
R=$(grep -ac "pool wants" "$L")
echo "REFUSALS $R since boot (claim: 0; each one used to cost a full re-prefill)"
[ "$R" = 0 ] && echo "PASS no hydrate refusal on this boot" || echo "FAIL refusals present - do not sign off"

# 3) health + the counters that only move when the tier is exercised
H=$(curl -s -m 10 -H "x-api-key: $KEY" "http://127.0.0.1:${LEGION_PORT:-8090}/health")
echo "$H" | python3 -c "
import json,sys
d=json.load(sys.stdin); t=d.get('conv_tier',{})
if not t: print('FAIL no conv_tier in /health'); sys.exit(1)
print('HEALTH status=%s walks=%s chains=%s blobs_ok=%s states_ok=%s stranded=%s aborts=%s upload_fails=%s pending_bytes=%s'
      % (d.get('status'), t.get('walks'), t.get('chains_present'), t.get('blobs_ok'), t.get('states_ok'),
         t.get('blobs_stranded'), t.get('revive_aborts'), t.get('upload_fails'), t.get('pending_bytes')))
sys.exit(0 if d.get('status')=='ok' and not t.get('revive_aborts') else 1)" \
    && echo "PASS health ok, revive_aborts=0" || echo "FAIL health or aborts - investigate before traffic returns"

echo "NEXT bash $D/eval/gate.sh $C ctfix-boot   # det x3 + IMG + undecl + boot-archive"
echo "VERIFY-END $(date +%H:%M:%S)"
