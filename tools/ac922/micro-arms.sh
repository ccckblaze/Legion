#!/bin/bash
# AC922 (#453): the --long-pipeline-micro arms, one boot per arm, on a bench-only port.
#
# Discipline: production 8090 must be stopped before this runs, and every arm boots on 8099,
# so no stray client can reach the engine under test (a bench taken with live traffic inside
# the same engine is not a bench).
cd /data/work/legion || exit 1
export LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
BPORT=8099
OUT=/data/work/legion/micro-arms.summary
STAMP=/data/work/legion/micro-arms.started
: > "$OUT"
date -u +%Y-%m-%dT%H:%M:%SZ > "$STAMP"

# Cards 0,1,3,4 are this lane's; anything else means a stray engine or a leaked process.
# LABELs must be unused ones: forkarm derives its common prefix from LABEL, and a label that an
# earlier conv-disk boot already wrote would come back off the 464 GiB tier and hand the baseline
# a free cache hit. Hence MF* here, not the F* names from the 20:xx and 21:5x boots.
free_cards() {
    for _ in $(seq 1 45); do
        u=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader \
            | awk -F, '$1==0||$1==1||$1==3||$1==4 {s+=$2} END {print s+0}')
        [ "${u:-99999}" -lt 600 ] && return 0
        sleep 4
    done
    echo "FAIL: cards 0,1,3,4 still hold ${u} MiB" | tee -a "$OUT"
    return 1
}

run_arm() {
    local lane=$1 label=$2 want_micro=$3
    echo "=== ARM $label (lane=$lane) $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
    local LE="/data/work/legion/lane-$lane.env"
    [ -r "$LE" ] || { echo "FAIL: no lane file $LE" | tee -a "$OUT"; return 1; }
    LEGION_LANE_ENV="$LE" ./legion-lane.sh 4 stop >>"$OUT" 2>&1
    free_cards || return 1
    local start_line pid L
    start_line=$(LEGION_PORT=$BPORT LEGION_LANE_ENV="$LE" \
        ./legion-lane.sh 4 start 2>&1 | tee -a "$OUT")
    pid=$(echo "$start_line" | sed -n 's/^start: pid \([0-9]*\).*/\1/p' | tail -1)
    [ -n "$pid" ] || { echo "FAIL: no pid from start" | tee -a "$OUT"; return 1; }
    L=$(echo "$start_line" | sed -n 's/^start: .*log \(.*\)$/\1/p' | tail -1)
    for _ in $(seq 1 60); do
        curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok && break
        sleep 5
    done
    curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok \
        || { echo "FAIL: engine $pid never answered on $BPORT" | tee -a "$OUT"; return 1; }
    echo "pid=$pid log=$L" | tee -a "$OUT"
    grep -E "keep the hottest|step compute buffers|VRAM after load" "$L" | tail -6 >>"$OUT"
    local CMD; CMD=$(tr '\0' ' ' <"/proc/$pid/cmdline")
    # A missing lane file is not an error: `[ -r ] && . file` just skips it, and the boot comes up
    # in the launcher's bare default (no --spec mtp, no conv-disk, --max-batch-tokens 4096, and the
    # src tree instead of the pinned bin). That silently burned one 20-minute arm on 2026-12-01,
    # so assert the shape instead of trusting the filename.
    for needle in "--conv-disk" "--spec mtp" "--resident-window-budget" "--mmproj"; do
        case "$CMD" in
          *"$needle"*) ;;
          *) echo "FAIL: lane not sourced - argv has no $needle" | tee -a "$OUT"; return 1 ;;
        esac
    done
    local gotm; gotm=$(printf '%s' "$CMD" | grep -oE -- '--long-pipeline-micro [0-9]+' | tail -1 | awk '{print $2}')
    echo "argv micro=$gotm want=$want_micro  $(printf '%s' "$CMD" | grep -oE -- '--long-micro-per-stage [0-9.]+')" | tee -a "$OUT"
    printf '%s\n' "$CMD" | grep -oE -- '--max-batch-tokens [0-9]+' >>"$OUT"
    [ "$gotm" = "$want_micro" ] || { echo "FAIL: micro $gotm != $want_micro" | tee -a "$OUT"; return 1; }
    # The det probe runs empty-load, before the storm, so it stays comparable with the anchor
    # taken the same way. micro claims "same outputs"; discipline says we still spot-check.
    echo "--- det3 (empty load) ---" >>"$OUT"
    DETPORT="$BPORT" python3 det3.py 2>&1 | tee -a "$OUT"
    python3 forkarm.py "$label" "$BPORT" 131072 8192 4 20 2>&1 | tee -a "$OUT"
    sleep 3
    echo "--- lend self-describe ---" >>"$OUT"
    grep -E "keep the hottest|lent|long_mib" "$L" | tail -8 >>"$OUT"
    echo "--- reqlog ---" >>"$OUT"
    python3 reqlog.py "$L" "$(cat "$STAMP")" >>"$OUT" 2>&1
    echo "--- steplog ---" >>"$OUT"
    python3 steplog.py "$L" >>"$OUT" 2>&1
    tar czf "logs/archive/$(date +%Y%m%d-%H%M%S)-$label.tar.gz" "$L" "forkarm-$label.jsonl" 2>/dev/null
    LEGION_LANE_ENV="/data/work/legion/$lane.env" ./legion-lane.sh 4 stop >>"$OUT" 2>&1
    sleep 5
}

for spec in "stepA MF1024 1024" "stepB MF4096 4096" "stepC MF8192 8192"; do
    set -- $spec
    run_arm "$1" "$2" "$3"
    echo "arm $2 rc=$?" >>"$OUT"
done
echo "=== ALL DONE $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
touch /data/work/legion/micro-arms.done
