#!/bin/bash
# AC922 (#456): the 4-card J pair for ticket 6 - the release condition, measured.
#
# Arms (docs/ac922-prefix-inflight-join.md 6, revised after the first smoke showed the
# park was a no-op and after the D3/D0N per-request ledger 10.4 moved the failure from
# "depth" to "release"):
#   J0  flag off                  - the adopted production shape, the control
#   J1  --admit-prefix-wait-ms 120000 - patience past the leader's ~90 s prefill: the join
#   J2  --admit-prefix-wait-ms 60000  - patience mid-prefill: join the saved part, admit on deadline
#   J3  --admit-prefix-wait-ms 15000  - a hair off: bounds the tail of the response
#
# What decides: reuse (forksum), storm wall clock, and the follower queue_ms. The expected
# direction is reuse 47 -> ~70% and storm -20~40%. Greedy on the followers is shape-dependent
# (established), so text equality is NOT a criterion here; det x3 on each boot is.
#
# Discipline, encoded: the engine answers on 8099 only (production 8090 is stopped for the
# window), a fresh tier directory per arm (boot order cannot decide who hits), the same LABEL
# across arms (same corpus, fresh-seeded since 92b14ca), and every arm prints its argv asserts.
cd /data/work/legion || exit 1
export LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
TOOLS=/data/work/legion-src-tier/tools/ac922
PY=python3
BPORT=${JP_PORT:-8099}
CARDS=${JP_CARDS:-4}
OUT=${JP_OUT:-/data/work/legion/j-pair.summary}
LABEL=${JP_LABEL:-JP456}
COMMON=${JP_COMMON:-131072}
TAIL=${JP_TAIL:-8192}
N=${JP_N:-4}
GAP=${JP_GAP:-20}
: > "$OUT"
rm -f /data/work/legion/j-pair.done

arm() { # $1 = name, $2 = extra argv
    local RIDIR=/data/cache/conv-tier-$1
    echo "=== boot $1 '$2' $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
    {
        echo "source /data/work/legion/lane.env"
        echo "export LEGION_BIN=/data/work/legion/bin-join"
        echo "export LEGION_PORT=$BPORT"
        echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $RIDIR --conv-disk-gib 128 $2\""
    } > /data/work/legion/lane-$1.env
    LEGION_LANE_ENV=/data/work/legion/lane-$1.env ./legion-lane.sh "$CARDS" stop >>"$OUT" 2>&1
    rm -rf "$RIDIR"; mkdir -p "$RIDIR"
    local sl pid L
    sl=$(LEGION_PORT=$BPORT LEGION_LANE_ENV=/data/work/legion/lane-$1.env ./legion-lane.sh "$CARDS" start 2>&1 | tee -a "$OUT")
    pid=$(printf '%s\n' "$sl" | sed -n 's/^start: pid \([0-9]*\).*/\1/p' | tail -1)
    L=$(printf '%s\n' "$sl" | sed -n 's/^start: .*log \(.*\)$/\1/p' | tail -1)
    [ -n "$pid" ] || { echo "FAIL: no pid $1" | tee -a "$OUT"; return 1; }
    for _ in $(seq 1 60); do
        curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok && break
        sleep 5
    done
    curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok \
        || { echo "FAIL: $1 engine $pid never answered" | tee -a "$OUT"; return 1; }
    local CMD
    CMD=$(tr '\0' ' ' <"/proc/$pid/cmdline")
    case "$CMD" in *"/data/cache/conv-tier-prod"*) echo "FAIL: $1 points at the production tier" | tee -a "$OUT"; return 1 ;; esac
    [ "$(printf '%s\n' "$CMD" | tr ' ' '\n' | grep -c '^--conv-disk$')" = 1 ] \
        || { echo "FAIL: $1 --conv-disk duplicated" | tee -a "$OUT"; return 1; }
    if [ -z "$2" ]; then
        case "$CMD" in *"--admit-prefix-wait-ms"*) echo "FAIL: $1 carries the flag" | tee -a "$OUT"; return 1 ;; esac
    else
        case "$CMD" in *"$2"*) ;; *) echo "FAIL: $1 argv missing [$2]" | tee -a "$OUT"; return 1 ;; esac
    fi
    echo "pid=$pid arm=$1 argv-asserts-passed" | tee -a "$OUT"
    echo "$LABEL $1 det3:" | tee -a "$OUT"
    DETPORT=$BPORT $PY "$TOOLS/det3.py" 2>&1 | tail -4 | tee -a "$OUT"
    $PY "$TOOLS/forkarm.py" "$LABEL$1" "$BPORT" "$COMMON" "$TAIL" "$N" "$GAP" 2>&1 | tee -a "$OUT"
    sleep 30
    echo "$LABEL $1 forksum:" | tee -a "$OUT"
    $PY "$TOOLS/forksum.py" "$L" 2>&1 | tee -a "$OUT"
    grep -cE "admission: yielding" "$L" | sed 's/^/yield-lines: /' | tee -a "$OUT"
    grep -E "admission: yielding" "$L" | tail -4 | sed -E "s/^....-..-..T(..:..:..).*(prompt=[0-9]+ progress=[0-9]+).*/  \1 \2/" | tee -a "$OUT"
    cp -f "$L" "/data/work/legion/j-$1.log"
    LEGION_LANE_ENV=/data/work/legion/lane-$1.env ./legion-lane.sh "$CARDS" stop >>"$OUT" 2>&1
    sleep 8
}

arm J0 ""
arm J1 "--admit-prefix-wait-ms 120000"
arm J2 "--admit-prefix-wait-ms 60000"
arm J3 "--admit-prefix-wait-ms 15000"

echo "=== ALL DONE $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
touch /data/work/legion/j-pair.done
