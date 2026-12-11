#!/bin/bash
# s91loopm.sh - the margin numbers on the loop tier, with the fixed probe (docs 59.16).
#
# Why it exists: all three s87 probes ran before the probe fix landed (the rows=0 was the
# reasoning-token exclusion, see looppm.py), and by the time the fix deployed the L1/L1b/L0 arms
# had finished. The plain-read verdicts ARE banked: L1 cliff (drafter live), L1b cliff (drafter
# parked), L0 no cliff (control). What is missing is the nats column - one revive boot on the
# SAME tier s87l1 gets all of it: the geometry signature check makes only loop-shaped arms
# eligible, and the cliff text re-hydrates in minutes instead of a second cold prefill.
#
# env: S91_FRACS (default "0.25 0.5"), S91_RESTORE (default 1)
set -uo pipefail
cd /data/work/legion || exit 2
RESTORE=${S91_RESTORE:-1}
LOOPDIR=/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2
DRAFT_LOOP=/data/models/LLM/legion-models/mtp-qfn-loop64-Q8_0.gguf
TIER=/data/cache/conv-tier-s87l1
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export PORT=8099 LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AGG_URL=http://127.0.0.1:$PORT AGG_MODEL=qwen3.8-flash-next-test
export PM_URL=$AGG_URL
export FRACS=${S91_FRACS:-"0.25 0.5"}
key() { sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
log() { echo "S91 $* $(date -Is)"; }
eng() { pgrep -f "^/data/work/legion/bin.* serve" | head -1; }
restore() {
  rc=$?; trap - EXIT
  bash legion-lane.sh 4 stop >f6/s91.stop.log 2>&1
  [ "$RESTORE" = 1 ] || { log "exit rc=$rc, restore skipped"; exit $rc; }
  unset LEGION_LANE_ENV PORT LEGION_PORT LEGION_HOST_BIND
  bash legion-lane.sh 4 restart >f6/s91.reprod.log 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok \
    && { bash eval/parchive.sh "s91-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1; log "production back"; } \
    || log "PRODUCTION DOWN - f6/s91.reprod.log"
}
trap restore EXIT
eng >/dev/null && { log "FATAL an engine is up (pid $(eng)) - refusing"; exit 3; }
BASE=$(python3.11 eval/prodbase.py f6/prod.argv.raw) || exit 4
log "booting the loop arm on tier $TIER"
LEGION_ARM="$BASE --loop $LOOPDIR --loop-depth 2 --spec-draft $DRAFT_LOOP --spec-depth-stop 1 --conv-disk $TIER" \
  bash legion-lane.sh 4 restart >f6/s91.boot.log 2>&1 || { log "BOOTFAIL"; exit 5; }
for i in $(seq 1 240); do curl -s -m 3 "$AGG_URL/health" | grep -q ok && break; sleep 5; done
curl -s -m 3 "$AGG_URL/health" | grep -q ok || { log "NOHEALTH"; exit 6; }
curl -s -m 3 "$AGG_URL/health" | python3.11 -c 'import json,sys; d=json.load(sys.stdin)
print("S91   tier: walks=%s chains=%s hydrated_tokens=%s" % (d["conv_tier"]["walks"], d["conv_tier"]["chains_present"], d["conv_tier"]["tokens_hydrated"]))'
for f in $FRACS; do
  PM_TEXT="/data/work/legion/f6/rp-fit-$f.txt" PM_TAG="L1m-f$f" python3.11 -u eval/looppm.py 2>&1 | tee "f6/looppm-L1m-f$f.txt"
done
log "margin arms done"
