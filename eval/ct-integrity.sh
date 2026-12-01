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
# Three boots, because two claims were being proved with one and the second was unsatisfiable by
# construction. Boot 2 is CLEAN and proves the cold tier is worth anything at all: a conversation
# parked before a restart comes back onto at least two prefix-cache state boundaries. Boot 3 carries
# the manufactured hole and proves the fix: the stranded blob is named, hydration does not abort,
# the answer stays byte-identical, and a conversation that does not share the cut chain still
# revives to full depth. Two fixtures with disjoint chains make that last part checkable without
# knowing where in a chain the hole sits - which is impossible to know offline, because manifest
# shards are keyed by chain-hash, so shard order is not park order and an entry's position says
# nothing about its depth.
set -uo pipefail
D=${LEGION_DIR:-/data/work/legion}
BIN=${1:-/data/work/legion-tier-target/release/legion}
CARDS=${2:-2}
LANE=$D/legion-lane.sh
SRC=${LEGION_SRC:-/data/work/legion-src-tier}
[ "$CARDS" = 2 ] && PORT=${CT_PORT:-8097} || PORT=${CT_PORT:-8090}
DIR=${CT_TIER:-/data/cache/ct-gate-$CARDS}
GIB=${CT_GIB:-8}
# Sized to the mechanism, not to a round number. FILL is ~4 characters per token, and hydrate needs
# a prompt spanning at least two prefix-cache state boundaries (16384 tokens) to have anywhere to
# resume onto - 30000 nominal was 8044 real tokens and produced no plan at all, while a deeper prompt
# on two cards walks into the step buffer's VRAM floor. 76000 lands near 20K tokens: two boundaries,
# ~317 blocks, ~0.4 GiB against an 8 GiB scratch tier.
WIN=${CT_WIN:-76000}
TA=${CT_TAG_A:-cta}
TB=${CT_TAG_B:-ctb}
KV_BLOCK=${CT_BLOCK_TOKENS:-64}
# Not /tmp: a reboot wipes it, and this state must survive a lane restart but must NOT survive a
# machine restart as if the fixture had still been parked.
export REVIVE_STATE_DIR=${REVIVE_STATE_DIR:-$D/run}
mkdir -p "$REVIVE_STATE_DIR"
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
# env with exactly one line changed, and then proves the boot by the behaviour the fix added,
# rather than by which path it meant to start.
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
rm -f "$REVIVE_STATE_DIR"/revive-$TA.json "$REVIVE_STATE_DIR"/revive-$TB.json

boot || { echo "BOOT-1 FAILED (failed boot, or a boot that is not the tested binary)"; tail -20 "$(ls -t "$D"/logs/legion-$CARDS-*.log | head -1)"; exit 1; }
say "boot 1 (tested bin)" "ok $(grep -ao 'version="[^"]*"' "$LOG" | head -1) [tree ${HEAD_SHA:-?}]"
NEW=$(python3 "$D/eval/revive.py" new "$TA" "$WIN") || { echo "PARK A FAILED"; echo "$NEW"; exit 1; }
echo "park A $NEW"
# `HydrateTask::plan` refuses to build a plan without a saved state at some boundary in the run
# (conv_tier.rs:1680): a stateless model hydrates anywhere, but this one has GDN/PLE state, so a
# conversation shorter than the prefix-cache interval has nothing to resume onto and hydrate is
# silently off. The gate would then "pass" its abort checks while never touching the tier at all,
# so the fixture's real length is a precondition, asserted here rather than inferred from a zero.
PROMPT=$(printf '%s' "$NEW" | sed -n 's/.*"prompt": \([0-9]*\).*/\1/p')
[ "${PROMPT:-0}" -ge $(( ${CT_STATE_INTERVAL:-8192} * 2 )) ] && st=ok || st="prompt:${PROMPT:-?}"
chk "fixture spans 2 state boundaries" "$st"
python3 "$D/eval/revive.py" new "$TB" "$WIN" >/dev/null || { echo "PARK B FAILED"; exit 1; }
sleep 25
n=$(find "$DIR/blocks" -name '*.bin' 2>/dev/null | wc -l)
want=$(( PROMPT / KV_BLOCK + 100 ))
[ "$n" -gt "$want" ] && st=ok || st="blobs:$n want:>$want"
chk "both fixtures dumped" "$st"
say "blobs after park" "$n (two chains of ~$(( PROMPT / KV_BLOCK )), plus the lane warmup)"
h1=$(curl -s -m 5 -H "x-api-key: $KEY" "http://127.0.0.1:$PORT/health")
echo "  health conv_tier: $(echo "$h1" | python3 -c 'import sys,json; d=json.load(sys.stdin).get("conv_tier") or {}; print({k:d.get(k) for k in ("blobs_ok","revive_aborts","blobs_mismatch")})' 2>/dev/null)"

# ---------------------------------------------------------------- boot 2: the value claim
bash "$LANE" "$CARDS" stop >/dev/null 2>&1
sleep 5
boot || { echo "BOOT-2 FAILED"; tail -30 "$LOG"; exit 1; }
say "boot 2" "clean restart onto the parked tier"
for t in "$TA" "$TB"; do
    out=$(python3 "$D/eval/revive.py" check "$t"); rc=$?
    say "revive clean $t" "$([ $rc = 0 ] && echo PASS || echo FAIL)"
    echo "  $out"
    [ $rc = 0 ] || fails=$((fails+1))
done

# ---------------------------------------------------------------- boot 3: the fix claim
bash "$LANE" "$CARDS" stop >/dev/null 2>&1
sleep 5
tam=$(python3 "$D/eval/ct_tamper.py" "$DIR" stranded)
echo "$tam" | tail -1
TP=$(printf '%s' "$tam" | grep -ao 'chain=[0-9a-f]*' | head -1 | cut -d= -f2)
tam=$(python3 "$D/eval/ct_tamper.py" "$DIR" orphan)
echo "$tam" | tail -1
OP=$(printf '%s' "$tam" | grep -ao 'path=[^ ]*' | head -1 | cut -d= -f2)
say "tamper stranded chain" "${TP:0:16}... (depth in chain: not knowable offline)"

# The reclaim is an offline tool now (`557d14b` chose a script over a boot-time unlinker, so two
# mechanisms never delete files at startup). Check it sees the litter, then let it take the litter.
sw0=$(python3 "$D/eval/ct-sweep.py" "$DIR" --min-age-min 0 | sed -n 's/.* stranded=\([0-9]*\).*/\1/p')
[ "${sw0:-x}" = 1 ] && st=ok || st="got:$sw0"
chk "ct-sweep names the orphan" "$st"
sw1=$(python3 "$D/eval/ct-sweep.py" "$DIR" --apply --min-age-min 0 --quiet | sed -n 's/.*deleted=\([0-9]*\).*/\1/p')
[ "${sw1:-x}" = 1 ] && st=ok || st="got:$sw1"
chk "ct-sweep reclaims it" "$st"
# The exact file, not a shard directory: a shard is keyed by chain-hash prefix, so real blobs land
# in it too, and "blocks/a7/ is empty" was never the claim (it failed the moment a fixture grew).
[ -n "$OP" ] && [ ! -e "$OP" ] && st=ok || st="${OP:-no path reported}"
chk "orphan file gone" "$st"

boot || { echo "BOOT-3 FAILED"; tail -30 "$LOG"; exit 1; }
line=$(grep -m1 "conv tier: live" "$LOG")
str=$(echo "$line" | sed -n 's/.* \([0-9]*\) stranded.*/\1/p')
[ "${str:-x}" = 1 ] && st=ok || st="got:$str"
chk "boot reports stranded" "$st"
fgy=$(echo "$line" | sed -n 's/.* \([0-9]*\) foreign entries.*/\1/p')
say "boot foreign entries" "${fgy:-?}"
refused=$(grep -c "conv tier: hydrate block" "$LOG")
[ "$refused" = 0 ] && st=ok || st="count:$refused"
chk "no hydrate refusal logged" "$st"

# With one chain cut, at least one fixture must still come back to full depth: that is the whole
# point of skipping a bad block instead of dropping the entry. Both may qualify if the cut landed
# on a chain neither owns. `sha_match` is asserted separately, because a hole may shorten a revive
# but must never corrupt one.
CA=0; CB=0
for t in "$TA" "$TB"; do
    out=$(python3 "$D/eval/revive.py" check "$t")
    say "revive w/ hole $t" "$(printf '%s' "$out" | grep -q '"revive": true' && echo full || echo short)"
    echo "  $out"
    v=$(printf '%s' "$out" | sed -n 's/.*"cached": \([0-9]*\).*/\1/p'); v=${v:-0}
    [ "$t" = "$TA" ] && CA=$v || CB=$v
    printf '%s' "$out" | grep -q '"sha_match": true' || { say "answer unchanged ($t)" "FAIL"; fails=$((fails+1)); }
done
best=$CA; [ "$CB" -gt "$best" ] && best=$CB
[ "$best" -ge "$REVIVE_MIN_CACHED" ] && st=ok || st="best:$CA/$CB need:$REVIVE_MIN_CACHED"
chk "a neighbour of the hole revives full" "$st"
# When this fails, the distinction that matters is "no chain matched" versus "a chain matched and
# the engine refused to place it", and only the engine's own walk lines say which.
say "engine walk" "$(grep -a 'conv tier: hydrated' "$LOG" | tail -4 | sed 's/.*conv tier/conv tier/' | tr '\n' ' ')"
# Second witness, independent of the API's usage object: the engine's own hydrate line has to show a
# deep restore, or whatever the numbers above measured came from a cache that did not survive here.
hmax=$(grep -ao 'conv tier: hydrated blocks=[0-9]* tokens=[0-9]*' "$LOG" | sed 's/.*tokens=//' | sort -n | tail -1)
[ "${hmax:-0}" -ge "$REVIVE_MIN_CACHED" ] && st=ok || st="deepest:${hmax:-none}"
chk "engine attests a deep hydrate" "$st"
h2=$(curl -s -m 5 -H "x-api-key: $KEY" "http://127.0.0.1:$PORT/health")
up=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
[ "$up" = 200 ] && st=ok || st="http:$up"
chk "lane survived the revive" "$st"
ab=$(echo "$h2" | python3 -c 'import sys,json; print((json.load(sys.stdin).get("conv_tier") or {}).get("revive_aborts","-"))' 2>/dev/null)
[ "$ab" = 0 ] && st=ok || st="aborts:$ab"
chk "revive_aborts == 0" "$st"
sd=$(echo "$h2" | python3 -c 'import sys,json; print((json.load(sys.stdin).get("conv_tier") or {}).get("blobs_stranded","-"))' 2>/dev/null)
say "blobs_stranded counter" "${sd:-?} (the pre-fix shape, counted rather than fatal)"

echo "=== verdict: $([ $fails = 0 ] && echo PASS || echo "$fails FAILED") ==="
bash "$LANE" "$CARDS" stop >/dev/null 2>&1
exit $fails
