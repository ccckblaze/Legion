#!/bin/bash
# AC922 (#454): on top of the adopted micro=4096 shape, chase the reuse-rate multiplier.
# The 4096 arm lifted cross-request reuse 13.1% -> 37.8%.  The ceiling for this fixture is
# 3*131072/(4*147763) = 66.5% aggregate (88.7% is the per-follower bound, not the aggregate
# one - see docs/ac922-prefill-shaping.md 9.2), so there is about 1.4x left to chase.  Levers:
#   D1 --long-dataflow-async   (upstream: "same kernels and bytes, same outputs", aimed at
#                               long prompts over 3-4 GPUs - our exact geometry)
#   D2 --prefix-cache-states 24 (default 4; 1424 states exist on the tier, 4 slots per boot
#                               is a plausible cap on how many fork branches can be resumed)
#   D3 --prefill-slots 1       (disproved under micro=1024; that toll was measured while a deep
#                               prompt held the admission lane 167 s, at 4096 it holds it 74 s)
#   D4 D1+D2                   (do the two channels stack?  D1 and D2 landed 0.2% apart on
#                               MiB/token, which is suspicious)
# D0 is the adopted shape re-measured with a fresh label, so the three are same-generation
# and same-tier-state comparisons rather than a read against a 30-minute-old boot.
cd /data/work/legion || exit 1
export LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
BPORT=8099
# ROUND keeps a second pass from overwriting the first pass's evidence.
ROUND="${ROUND:-1}"
OUT=/data/work/legion/depth-arms${ROUND}.summary
STAMP=/data/work/legion/depth-arms${ROUND}.started
: > "$OUT"
date -u +%Y-%m-%dT%H:%M:%SZ > "$STAMP"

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
    local lane=$1 label=$2 want=$3
    local LE="/data/work/legion/lane-$lane.env"
    echo "=== ARM $label (lane=$lane) $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
    [ -r "$LE" ] || { echo "FAIL: no lane file $LE" | tee -a "$OUT"; return 1; }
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
        || { echo "FAIL: engine $pid never answered" | tee -a "$OUT"; return 1; }
    CMD=$(tr '\0' ' ' <"/proc/$pid/cmdline")
    # assert the lane really was sourced, and that this arm's own delta survived
    for needle in "--conv-disk" "--spec mtp" "--resident-window-budget" "--mmproj" \
                  "--long-pipeline-micro 4096" "--long-micro-per-stage 0" "$want"; do
        case "$CMD" in
          *"$needle"*) ;;
          *) echo "FAIL: argv missing [$needle]" | tee -a "$OUT"; return 1 ;;
        esac
    done
    echo "pid=$pid log=$L  argv-asserts-passed" | tee -a "$OUT"
    grep -E "step compute buffers|keep the hottest" "$L" | tail -5 >>"$OUT"
    echo "--- det3 (empty load) ---" >>"$OUT"
    DETPORT="$BPORT" python3 det3.py 2>&1 | tee -a "$OUT"
    python3 forkarm.py "$label" "$BPORT" 131072 8192 4 20 2>&1 | tee -a "$OUT"
    sleep 3
    echo "--- reqlog ---" >>"$OUT"
    python3 reqlog.py "$L" "$(cat "$STAMP")" 2>&1 | head -3 | tail -1 >>"$OUT"
    echo "--- steplog ---" >>"$OUT"
    python3 steplog.py "$L" >>"$OUT" 2>&1
    echo "--- decode tg per stream ---" >>"$OUT"
    grep -E "request done prompt_tokens=1[0-9]{5}" "$L" \
      | sed -E 's/.*cached_tokens=([0-9]+).*prefill_seconds=([0-9.]+) decode_tok_s=([0-9.]+) prefill_model_gb=([0-9.]+).*prefill_link_gb_s=([0-9.]+).*/  cached=\1 pf=\2 tg=\3 pf_gb=\4 link=\5/' >>"$OUT"
    tar czf "logs/archive/$(date +%Y%m%d-%H%M%S)-$label.tar.gz" "$L" "forkarm-$label.jsonl" 2>/dev/null
    LEGION_LANE_ENV="$LE" ./legion-lane.sh 4 stop >>"$OUT" 2>&1
    sleep 5
}

# Arms run in the order given on the command line:  depth-arms.sh d1 d3 d4
# A lane file is lane-<name>.env in the same dir as this script's $LE default; the label is
# the lane uppercased plus N, so a re-measurement is a new lane (d1b -> D1BN) and the cold
# tier cannot have seen its text.  See docs/ac922-prefill-shaping.md section 9.
# Each needs lane-<name>.env and a needle in that needle list asserting the lane was sourced.
arm_needle() {
    case "$1" in
        d0) echo "--prefix-cache-states 4" ;;
        d1) echo "--long-dataflow-async" ;;
        d2) echo "--prefix-cache-states 24" ;;
        d3) echo "--prefill-slots 1" ;;
        d4) echo "--long-dataflow-async" ;;
        d5) echo "--prefix-cache-states 48" ;;
        d6) echo "--prefix-cache-states 96" ;;
        d0c) echo "--prefix-cache-states 4" ;;
        d1b) echo "--long-dataflow-async" ;;
        d0b) echo "--prefix-cache-states 4" ;;
        *) echo "" ;;
    esac
}

for lane in ${*:-d0 d1 d2}; do
    label="$(printf '%s' "$lane" | tr 'a-z' 'A-Z')N"
    run_arm "$lane" "$label" "$(arm_needle "$lane")"
    echo "arm $label rc=$?" >>"$OUT"
done
echo "=== ALL DONE $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
    touch "/data/work/legion/depth-arms${ROUND}.done"
