#!/bin/bash
# AC922 (#455): the resume-vs-recompute gate, run one conversation at a time.
#
# What `ri-pair.sh` found: with four concurrent deep sessions the gate declared itself invalid,
# because turn 1 differed between the two boots for three of the four rows (the first row, which
# is admitted alone, matched exactly). That is not the ring: two boots never compose the same
# windows for concurrent rows, and greedy output follows the batch shape (the standing discipline
# "a flag that changes the batch shape is non-bitwise"). The comparison was between two different
# schedules, not between two paths through the model.
#
# The same gate with ONE conversation at a time has a fixed shape: a single row is admitted alone
# in both boots, so turn 1 is a genuine precondition, and a turn-2 difference can only come from
# the path taken (disk resume) rather than from the schedule.
#
# Everything else is inherited from ri-pair.sh: the reference arm is states=0 because that is the
# only arm that never resumes (prefix caching off, lm.rs:1254) - a 4-vs-24 pair is blind, since the
# disk keeps every state and both rings would hit the same deepest anchor - and the tier directory
# is fresh per boot so boot order cannot decide which path a boot reads.
#
# It runs on the dev cards (2,5) because it measures equivalence, not speed. The numbers it
# prints must not be read as the 2-card performance of the ring; the 4-card measurement is already
# in the record (4 concurrent 131K rows, turn 2 recomputed in 340 s at states=0 against 7.6-8.1 s
# resumed at states=24).
cd /data/work/legion || exit 1
export LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
TOOLS=${RI_TOOLS:-/data/work/legion-src-tier/tools/ac922}
PY=${RI_PY:-python3}
CARDS=${RI_CARDS:-2}
BPORT=${RI_PORT:-8097}
OUT=${RI_OUT:-/data/work/legion/ri-seq.summary}
RIDIR=${RI_TIER:-/data/cache/ri-seq}
LABEL=${RI_LABEL:-SEQ455}
RI_GPUS=${RI_GPUS:-2,5}
# Deep enough to hold several save points (32768 / 8192 = 4 anchors), short enough that a 2-card
# boot does both turns of both arms inside one lane window.
TOKENS=${RI_TOKENS:-32768}
MAXTOK=${RI_MAXTOK:-64}
WAIT=${RI_WAIT:-15}
PRODTIER=/data/cache/conv-tier-prod
: > "$OUT"
rm -f /data/work/legion/ri-seq.done
rm -f "/data/work/legion/ri-$LABEL"*.json

free_cards() {
    for _ in $(seq 1 45); do
        u=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader \
            | awk -F, -v w="$RI_GPUS" 'BEGIN{n=split(w,a,",");for(i=1;i<=n;i++)m[a[i]]=1} m[$1]{s+=$2} END{print s+0}')
        [ "${u:-99999}" -lt 600 ] && return 0
        sleep 4
    done
    echo "FAIL: cards $RI_GPUS still hold ${u} MiB" | tee -a "$OUT"; return 1
}

run_boot() {
    local states=$1
    echo "=== ring $states $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
    cat > "/data/work/legion/lane-ri-seq$states.env" <<EOF
source /data/work/legion/lane.env
export LEGION_PREFIX_STATES=$states
export LEGION_EXTRA="\$LEGION_EXTRA --conv-disk $RIDIR --conv-disk-gib 128"
EOF
    LEGION_LANE_ENV="/data/work/legion/lane-ri-seq$states.env" ./legion-lane.sh "$CARDS" stop >>"$OUT" 2>&1
    free_cards || return 1
    rm -rf "$RIDIR"; mkdir -p "$RIDIR"
    local sl pid L
    sl=$(LEGION_PORT=$BPORT LEGION_LANE_ENV="/data/work/legion/lane-ri-seq$states.env" \
         ./legion-lane.sh "$CARDS" start 2>&1 | tee -a "$OUT")
    pid=$(printf '%s\n' "$sl" | sed -n 's/^start: pid \([0-9]*\).*/\1/p' | tail -1)
    L=$(printf '%s\n' "$sl" | sed -n 's/^start: .*log \(.*\)$/\1/p' | tail -1)
    [ -n "$pid" ] || { echo "FAIL: no pid from the lane script" | tee -a "$OUT"; return 1; }
    for _ in $(seq 1 60); do
        curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok && break
        sleep 5
    done
    curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok \
        || { echo "FAIL: ring $states engine $pid never answered" | tee -a "$OUT"; return 1; }
    local CMD
    CMD=$(tr '\0' ' ' <"/proc/$pid/cmdline")
    local ndup
    ndup=$(printf '%s\n' "$CMD" | tr ' ' '\n' | grep -c '^--conv-disk$')
    for needle in "--prefix-cache-states $states" "--conv-disk $RIDIR" "--gpus $CARDS"; do
        case "$CMD" in *"$needle"*) ;; *) echo "FAIL: argv missing [$needle]" | tee -a "$OUT"; return 1 ;; esac
    done
    case "$CMD" in *"$PRODTIER"*) echo "FAIL: argv still points at $PRODTIER" | tee -a "$OUT"; return 1 ;; esac
    [ "$ndup" = 1 ] || { echo "FAIL: $ndup --conv-disk flags in argv" | tee -a "$OUT"; return 1; }
    echo "pid=$pid ring=$states argv-asserts-passed" | tee -a "$OUT"
    grep -E "conv tier:" "$L" | tail -2 | tee -a "$OUT"
    $PY "$TOOLS/resume-integrity.py" "$LABEL" "$BPORT" "$TOKENS" "$MAXTOK" 1 "$WAIT" 2>&1 | tee -a "$OUT"
    cp -f "/data/work/legion/ri-$LABEL.json" "/data/work/legion/ri-$LABEL-s$states.json" 2>>"$OUT"
    echo "log=$L" >>"$OUT"
    grep -E "resume past the prompt|hydrated|revive" "$L" | tail -6 >>"$OUT"
    LEGION_LANE_ENV="/data/work/legion/lane-ri-seq$states.env" ./legion-lane.sh "$CARDS" stop >>"$OUT" 2>&1
    sleep 5
}

run_boot 0
run_boot 24

echo "=== verdict $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
$PY - "$LABEL" <<'PY' >>"$OUT" 2>&1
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
    print("GATE-INVALID: turn1 differs with a single row on the engine - greedy is not reproducible across boots here, so no sha gate can settle this question")
elif t2[0] == t2[1]:
    print("GATE-PASS: the disk-resume path is byte-identical to a cold recompute -> the ring is a pure performance knob")
else:
    print("GATE-FAIL: turn2 differs -> resume is a numerical path, not just a fast one")
    for i in range(len(t2[0])):
        if t2[0][i] != t2[1][i]:
            print("  r%d cold=%r... resumed=%r..." % (i, d[0]["t2"][i]["content"][:90],
                                                      d[24]["t2"][i]["content"][:90]))
PY
echo "=== ALL DONE $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
touch /data/work/legion/ri-seq.done
