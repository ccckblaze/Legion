#!/bin/bash
# AC922 (#455): the quality gate for raising --prefix-cache-states.
#
# Why a gate is needed: the ring decides which resume points keep a state, so a bigger ring moves
# more requests onto the disk-resume path instead of the recompute path. If those two paths are not
# byte-identical, the ring size is a quality knob, not a performance knob.
#
# Why the reference arm is states=0 and NOT the current production 4: the ring is a RAM cache of
# states, while the DISK keeps every state (log: "conv tier: N blocks N states on disk"). So for a
# session whose deepest anchor is on disk, ring 4 and ring 24 take the SAME path and must give the
# same bytes - a 4-vs-24 comparison is blind. states=0 turns prefix caching off entirely
# (lm.rs:1254), which is the only arm that never resumes, so it is the ground truth. Whatever it
# says also covers the 4 we ship today.
#
# Why the tier directory is wiped per boot: with the production tier in place the second boot
# resumes the FIRST boot's dump, so boot order - not the ring - changes the path taken. An empty
# tier makes each boot do turn 1 cold and turn 2 from its own dump. A separate directory (rather
# than wiping the real one) also leaves the production cold tier alone.
#
# Verdict: turn1 must match (both cold, sanity); turn2 is the gate. Validity: the reference arm
# must report cached=0 on every turn2, the experiment arm must report cached>0 on at least one.
cd /data/work/legion || exit 1
export LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
TOOLS=/data/work/legion-src-tier/tools/ac922
BPORT=8099
OUT=/data/work/legion/ri-pair.summary
RIDIR=/data/cache/ri-test
LABEL=RI455
PRODTIER=/data/cache/conv-tier-prod
: > "$OUT"
rm -f /data/work/legion/ri-pair.done
rm -f "/data/work/legion/ri-$LABEL"*.json

free_cards() {
    for _ in $(seq 1 45); do
        u=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader \
            | awk -F, '$1==0||$1==1||$1==3||$1==4 {s+=$2} END {print s+0}')
        [ "${u:-99999}" -lt 600 ] && return 0
        sleep 4
    done
    echo "FAIL: cards 0,1,3,4 still hold ${u} MiB" | tee -a "$OUT"; return 1
}

run_boot() {
    local states=$1
    echo "=== ring $states $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
    cat > "/data/work/legion/lane-ri$states.env" <<EOF
source /data/work/legion/lane.env
export LEGION_PREFIX_STATES=$states
export LEGION_EXTRA="\$LEGION_EXTRA --conv-disk $RIDIR --conv-disk-gib 200"
EOF
    LEGION_LANE_ENV="/data/work/legion/lane-ri$states.env" ./legion-lane.sh 4 stop >>"$OUT" 2>&1
    free_cards || return 1
    rm -rf "$RIDIR"; mkdir -p "$RIDIR"
    local sl pid L
    sl=$(LEGION_PORT=$BPORT LEGION_LANE_ENV="/data/work/legion/lane-ri$states.env" \
         ./legion-lane.sh 4 start 2>&1 | tee -a "$OUT")
    pid=$(printf '%s\n' "$sl" | sed -n 's/^start: pid \([0-9]*\).*/\1/p' | tail -1)
    L=$(printf '%s\n' "$sl" | sed -n 's/^start: .*log \(.*\)$/\1/p' | tail -1)
    for _ in $(seq 1 60); do
        curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok && break
        sleep 5
    done
    curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok \
        || { echo "FAIL: ring $states engine $pid never answered" | tee -a "$OUT"; return 1; }
    local CMD
    CMD=$(tr '\0' ' ' <"/proc/$pid/cmdline")
    # The launcher last-wins-dedupes, so the appended --conv-disk must be the ONLY one, and it
    # must not be the production tier: otherwise this boot reads the real cold tier and the pair
    # measures nothing.
    local ndup
    ndup=$(printf '%s\n' "$CMD" | tr ' ' '\n' | grep -c '^--conv-disk$')
    for needle in "--prefix-cache-states $states" "--conv-disk $RIDIR" "--long-pipeline-micro 4096"; do
        case "$CMD" in *"$needle"*) ;; *) echo "FAIL: argv missing [$needle]" | tee -a "$OUT"; return 1 ;; esac
    done
    case "$CMD" in *"$PRODTIER"*) echo "FAIL: argv still points at $PRODTIER" | tee -a "$OUT"; return 1 ;; esac
    [ "$ndup" = 1 ] || { echo "FAIL: $ndup --conv-disk flags in argv" | tee -a "$OUT"; return 1; }
    echo "pid=$pid ring=$states argv-asserts-passed" | tee -a "$OUT"
    grep -E "conv tier:" "$L" | tail -3 | tee -a "$OUT"
    python3 "$TOOLS/resume-integrity.py" "$LABEL" "$BPORT" 131072 64 4 25 2>&1 | tee -a "$OUT"
    cp -f "/data/work/legion/ri-$LABEL.json" "/data/work/legion/ri-$LABEL-s$states.json" 2>>"$OUT"
    echo "log=$L" >>"$OUT"
    grep -E "resume past the prompt|hydrated|revive" "$L" | tail -8 >>"$OUT"
    LEGION_LANE_ENV="/data/work/legion/lane-ri$states.env" ./legion-lane.sh 4 stop >>"$OUT" 2>&1
    sleep 5
}

run_boot 0
run_boot 24

echo "=== verdict $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
python3 - "$LABEL" <<'PY' >>"$OUT" 2>&1
import json, sys
lab = sys.argv[1]
d = {}
for s in (0, 24):
    try:
        d[s] = json.load(open("/data/work/legion/ri-%s-s%d.json" % (lab, s)))
    except Exception as e:
        print("GATE-INVALID: no json for states=%d (%s)" % (s, e)); sys.exit(0)
t1 = [x["sha"] for x in d[0]["t1"]], [x["sha"] for x in d[24]["t1"]]
t2 = [x["sha"] for x in d[0]["t2"]], [x["sha"] for x in d[24]["t2"]]
c0 = [x["cached"] for x in d[0]["t2"]]
c1 = [x["cached"] for x in d[24]["t2"]]
print("turn1 equal: %s   %s vs %s" % (t1[0] == t1[1], t1[0], t1[1]))
print("turn2 equal: %s   %s vs %s" % (t2[0] == t2[1], t2[0], t2[1]))
print("reference (states=0) turn2 cached: %s" % c0)
print("experiment (states=24) turn2 cached: %s" % c1)
if any(c0):
    print("GATE-INVALID: the reference arm reused something, so it is not a cold ground truth")
elif not any(c1):
    print("GATE-INVALID: the experiment arm never resumed from disk, so resume-vs-recompute was not tested")
elif t1[0] != t1[1]:
    print("GATE-INVALID: turn1 differs - something other than the ring changed between the boots")
elif t2[0] == t2[1]:
    print("GATE-PASS: the disk-resume path is byte-identical to a cold recompute -> the ring is a pure performance knob")
else:
    bad = [i for i in range(len(t2[0])) if t2[0][i] != t2[1][i]]
    print("GATE-FAIL: turn2 differs on sessions %s -> resume is a numerical path, not just a fast one" % bad)
    for i in bad:
        print("  r%d cold=%r... resumed=%r..." % (i, d[0]["t2"][i]["content"][:90],
                                                  d[24]["t2"][i]["content"][:90]))
PY
echo "=== ALL DONE $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
touch /data/work/legion/ri-pair.done
