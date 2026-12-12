#!/bin/bash
# AC922 (#453 follow-up): does a bigger micro-chunk steal the decode lane from *other* streams
# while a long prompt is borrowing the expert cache?  forkarm cannot answer this - every one of
# its streams is prefilling.  mixarm sends one deep cold prompt and probes short requests while
# it runs: their ttft is the toll charged to live decoding sessions.
cd /data/work/legion || exit 1
export LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
BPORT=8099
OUT=/data/work/legion/mix-arms.summary
: > "$OUT"

free_cards() {
    for _ in $(seq 1 45); do
        u=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader \
            | awk -F, '$1==0||$1==1||$1==3||$1==4 {s+=$2} END {print s+0}')
        [ "${u:-99999}" -lt 600 ] && return 0
        sleep 4
    done
    echo "FAIL: cards still hold ${u} MiB" | tee -a "$OUT"
    return 1
}

run_mix() {
    local lane=$1 label=$2 want_micro=$3
    local LE="/data/work/legion/lane-$lane.env"
    echo "=== MIX $label $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
    LEGION_LANE_ENV="$LE" ./legion-lane.sh 4 stop >>"$OUT" 2>&1
    free_cards || return 1
    local sl pid L CMD gotm
    sl=$(LEGION_PORT=$BPORT LEGION_LANE_ENV="$LE" ./legion-lane.sh 4 start 2>&1 | tee -a "$OUT")
    pid=$(printf '%s\n' "$sl" | sed -n 's/^start: pid \([0-9]*\).*/\1/p' | tail -1)
    L=$(printf '%s\n' "$sl" | sed -n 's/^start: .*log \(.*\)$/\1/p' | tail -1)
    for _ in $(seq 1 60); do
        curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok && break
        sleep 5
    done
    curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok \
        || { echo "FAIL: no health" | tee -a "$OUT"; return 1; }
    CMD=$(tr '\0' ' ' <"/proc/$pid/cmdline")
    case "$CMD" in
      *"--conv-disk"*"--spec mtp"*) ;;
      *) echo "FAIL: lane not sourced" | tee -a "$OUT"; return 1 ;;
    esac
    gotm=$(printf '%s' "$CMD" | grep -oE -- '--long-pipeline-micro [0-9]+' | tail -1 | awk '{print $2}')
    echo "pid=$pid micro=$gotm want=$want_micro" | tee -a "$OUT"
    [ "$gotm" = "$want_micro" ] || { echo "FAIL: micro mismatch" | tee -a "$OUT"; return 1; }
    python3 mixarm.py "$label" "$BPORT" 131072 30 4 2>&1 | tee -a "$OUT"
    echo "--- deep-stream bill ---" >>"$OUT"
    grep -E "request done prompt_tokens=1[0-9]{5}" "$L" \
      | sed -E 's/^(....:..:..).*prompt_tokens=([0-9]+) cached_tokens=([0-9]+).*seconds=([0-9.]+) prefill_seconds=([0-9.]+) decode_tok_s=([0-9.]+)/  pt=\2 cached=\3 wall=\4 pf=\5 tg=\6/' >>"$OUT"
    LEGION_LANE_ENV="$LE" ./legion-lane.sh 4 stop >>"$OUT" 2>&1
    sleep 5
}

for spec in "stepB MX4096 4096" "stepA MX1024 1024"; do
    set -- $spec
    run_mix "$1" "$2" "$3"
    echo "mix $2 rc=$?" >>"$OUT"
done
echo "=== MIX DONE $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
touch /data/work/legion/mix-arms.done
