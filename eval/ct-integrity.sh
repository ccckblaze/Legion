#!/bin/bash
# ct-integrity.sh [BIN] [CARDS] - the conv-tier integrity gate (AC922, runbook SS440).
#
# What it defends. A dump interrupted between the rename into place and the manifest rewrite
# leaves a short blob; `adopt_block` used to index whatever length that file had, signed with the
# live geometry, so `read_verified` passed (the bytes attest their own key) and `conv_hydrate_block`
# refused at placement time - and a refusal aborted the ENTIRE hydration: parked entry dropped,
# plan gone, the conversation re-prefilled from token zero. Production carried 13 such entries and
# 32,754 unreferenced blobs (38 GiB), with the byte ledger blind to 196 GiB of states.
#
# The gate boots a lane against a scratch tier, parks a real conversation, manufactures both
# shapes offline, then requires the restart to (1) report them, (2) still revive, (3) return the
# byte-identical answer, (4) show no hydrate refusal in the log.
set -uo pipefail
D=${LEGION_DIR:-/data/work/legion}
BIN=${1:-/data/work/legion-tier-target/release/legion}
CARDS=${2:-2}
LANE=$D/legion-lane.sh
SRC=${LEGION_SRC:-/data/work/legion-src-tier}
[ "$CARDS" = 2 ] && PORT=${CT_PORT:-8097} || PORT=${CT_PORT:-8090}
DIR=${CT_TIER:-/data/cache/ct-gate-$CARDS}
GIB=${CT_GIB:-8}
# Sized to the mechanism, not to a round number. FILL is ~5 characters per token, and hydrate needs
# a prompt spanning at least two prefix-cache state boundaries (16384 tokens) to have anywhere to
# resume onto - 30000 nominal was 8044 real tokens and produced no plan at all, while a deeper prompt
# on two cards walks into the step buffer's VRAM floor. 76000 lands near 20K tokens: two boundaries,
# ~320 blocks, ~0.4 GiB against an 8 GiB scratch tier.
WIN=${CT_WIN:-76000}
KEY=$(grep -m1 'LEGION_API_KEY' "$D/lane.env" | cut -d'"' -f2)
[ -n "$KEY" ] || { echo "no LEGION_API_KEY in $D/lane.env"; exit 2; }
export LEGION_BIN="$BIN" LEGION_PORT="$PORT" LB_URL="http://127.0.0.1:$PORT" LB_API_KEY="$KEY"
# The claim a cold revive can honour: the two state boundaries the fixture spans, less the slack of
# landing mid-block. Not "the whole prompt" - see revive.py.
export REVIVE_MIN_CACHED=$(( ${CT_STATE_INTERVAL:-8192} * 2 * 95 / 100 ))
ARM="--conv-disk $DIR --conv-disk-gib $GIB"
fails=0
say() { printf '%-26s %s\n' "$1" "$2"; }
chk() { if [ "$2" = ok ]; then say "$1" "PASS"; else say "$1" "FAIL"; fails=$((fails+1)); fi; }
wait_health() { for _ in $(seq 1 120); do curl -s -m 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0; sleep 5; done; return 1; }
# `LEGION_BIN` cannot be passed the way `LEGION_EXTRA` is: lane.env re-exports it unconditionally,
# so an arm's export is swallowed and the gate silently boots - and passes - whatever binary
# production runs. lane.sh honours LEGION_LANE_ENV instead, so the gate gets its own copy of the
# env with exactly one line changed, and then proves the boot by the version the engine stamps
# itself, rather than by which path it meant to start.
# From the artifact's own stamp, not the working tree: the tree moves whenever a commit lands, while
# the binary under test keeps the commit it was built from. Fall back to the tree only for an
# unstamped build, where that is the best guess available.
HEAD_SHA=$(awk -F= '/^head=/{print substr($2,1,7)}' "$BIN.stamp" 2>/dev/null)
[ -n "$HEAD_SHA" ] || HEAD_SHA=$(git -C "$SRC" rev-parse --short HEAD 2>/dev/null)
GENV=$D/lane.env.gate$CARDS
sed -e "s#^export LEGION_BIN=.*#export LEGION_BIN=$BIN#" "$D/lane.env" >"$GENV" \
    || { echo "cannot write $GENV"; exit 2; }
echo "export LEGION_PORT=$PORT" >>"$GENV"
echo "gate env: bin=$BIN head=${HEAD_SHA:-?} port=$PORT tier=$DIR"
boot() { # boot [extra]
  LEGION_LANE_ENV="$GENV" LEGION_ARM="$ARM ${1:-}" bash "$LANE" "$CARDS" restart >/dev/null 2>&1 || return 1
  wait_health || return 1
  LOG=$(ls -t "$D"/logs/legion-$CARDS-*.log | head -1)
  # Prove the fix is in by the behaviour under test, not by a version string: build.rs bakes
  # LEGION_GIT_HASH without a rerun-if-changed on .git, so the banner keeps naming the commit some
  # earlier build was made from, and an assertion on it rejects a correct binary (measured: banner
  # f63f3aa under a tree at 65ca08a). The `stranded` field only exists in the boot line of a binary
  # carrying E1+E2, which is exactly what this gate is for.
  grep -aq "conv tier: live .*stranded" "$LOG"
}

echo "=== conv-tier integrity gate: bin=$(basename "$BIN") cards=$CARDS port=$PORT tier=$DIR ==="
bash "$LANE" "$CARDS" stop >/dev/null 2>&1
sleep 3
rm -rf "$DIR"; mkdir -p "$DIR"

boot || { echo "BOOT-1 FAILED (failed boot, or a boot that is not the tested binary)"; tail -20 "$(ls -t "$D"/logs/legion-$CARDS-*.log | head -1)"; exit 1; }
say "boot 1 (tested bin)" "ok $(grep -ao 'version="[^"]*"' "$LOG" | head -1) [tree ${HEAD_SHA:-?}]"
NEW=$(python3 "$D/eval/revive.py" new ctg "$WIN") || { echo "PARK FAILED"; echo "$NEW"; exit 1; }
echo "$NEW"
# `HydrateTask::plan` refuses to build a plan without a saved state at some boundary in the run
# (conv_tier.rs:1680): a stateless model hydrates anywhere, but this one has GDN/PLE state, so a
# conversation shorter than the prefix-cache interval has nothing to resume onto and hydrate is
# silently off. The gate would then "pass" its abort checks while never touching the tier at all,
# so the fixture's real length is a precondition, asserted here rather than inferred from a zero.
PROMPT=$(printf '%s' "$NEW" | sed -n 's/.*"prompt": \([0-9]*\).*/\1/p')
[ "${PROMPT:-0}" -ge $(( ${CT_STATE_INTERVAL:-8192} * 2 )) ] && st=ok || st="prompt:${PROMPT:-?}"
chk "fixture spans 2 state boundaries" "$st"
sleep 20
n=$(find "$DIR/blocks" -name '*.bin' 2>/dev/null | wc -l)
[ "$n" -gt 20 ] && st=ok || st=none
chk "dumps landed on disk" "$st"
say "blobs after park" "$n"
h1=$(curl -s -m 5 -H "x-api-key: $KEY" "http://127.0.0.1:$PORT/health")
echo "  health conv_tier: $(echo "$h1" | python3 -c 'import sys,json; d=json.load(sys.stdin).get("conv_tier") or {}; print({k:d.get(k) for k in ("blobs_ok","revive_aborts","blobs_mismatch")})' 2>/dev/null)"

bash "$LANE" "$CARDS" stop >/dev/null 2>&1
sleep 5
python3 "$D/eval/ct_tamper.py" "$DIR" stranded | tail -1
python3 "$D/eval/ct_tamper.py" "$DIR" orphan  | tail -1

# The reclaim is an offline tool now (`557d14b` chose a script over a boot-time unlinker, so two
# mechanisms never delete files at startup). Check it sees the litter, then let it take the litter.
sw0=$(python3 "$D/eval/ct-sweep.py" "$DIR" --min-age-min 0 | sed -n 's/.* stranded=\([0-9]*\).*/\1/p')
[ "${sw0:-x}" = 1 ] && st=ok || st="got:$sw0"
chk "ct-sweep names the orphan" "$st"
sw1=$(python3 "$D/eval/ct-sweep.py" "$DIR" --apply --min-age-min 0 --quiet | sed -n 's/.*deleted=\([0-9]*\).*/\1/p')
[ "${sw1:-x}" = 1 ] && st=ok || st="got:$sw1"
chk "ct-sweep reclaims it" "$st"
left=$(ls "$DIR"/blocks/a7/*.bin 2>/dev/null | wc -l)
[ "$left" = 0 ] && st=ok || st="still there"
chk "orphan file gone" "$st"

boot || { echo "BOOT-2 FAILED"; tail -30 "$LOG"; exit 1; }
line=$(grep -m1 "conv tier: live" "$LOG")
str=$(echo "$line" | sed -n 's/.* \([0-9]*\) stranded.*/\1/p')
[ "${str:-x}" = 1 ] && st=ok || st="got:$str"
chk "boot reports stranded" "$st"
fgy=$(echo "$line" | sed -n 's/.* \([0-9]*\) foreign entries.*/\1/p')
say "boot foreign entries" "${fgy:-?}"
refused=$(grep -c "conv tier: hydrate block" "$LOG")
[ "$refused" = 0 ] && st=ok || st="count:$refused"
chk "no hydrate refusal logged" "$st"

if python3 "$D/eval/revive.py" check ctg; then st=ok; else st="revive mismatch"; fi
chk "revive after tamper" "$st"
# When this fails, the distinction that matters is "no chain matched" versus "a chain matched and
# the engine refused to place it", and only the engine's own walk lines say which.
say "engine walk" "$(grep -a 'conv tier: hydrated' "$LOG" | tail -2 | sed 's/.*conv tier/conv tier/' | tr '\n' ' ')"
h2=$(curl -s -m 5 -H "x-api-key: $KEY" "http://127.0.0.1:$PORT/health")
up=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
[ "$up" = 200 ] && st=ok || st="http:$up"
chk "lane survived the revive" "$st"
ab=$(echo "$h2" | python3 -c 'import sys,json; print((json.load(sys.stdin).get("conv_tier") or {}).get("revive_aborts","-"))' 2>/dev/null)
[ "$ab" = 0 ] && st=ok || st="aborts:$ab"
chk "revive_aborts == 0" "$st"

echo "=== verdict: $([ $fails = 0 ] && echo PASS || echo "$fails FAILED") ==="
bash "$LANE" "$CARDS" stop >/dev/null 2>&1
exit $fails
