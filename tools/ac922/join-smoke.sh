#!/bin/bash
# AC922 (#456): dev smoke for the prefix-join binary (bin-join).
#
# Three claims, in order:
#  1. boot with the production shape and the flag OFF answers and stays internally
#     deterministic (det x3 inside one boot);
#  2. the same boot with `--admit-prefix-wait-ms 60000` answers the det corpus
#     BYTE-IDENTICAL to claim 1 - a single row has no prefilling sibling, so ticket 6
#     must be invisible to it; this is the strongest cheap proof the patch never
#     touches the numerical path, only the release condition;
#  3. two forked rows (shared 32768-token prefix) admitted concurrently DO show the
#     yield line, and the follower's `cached` goes from ~0 (flag off) to >= 32768
#     (flag on) - the release condition, not the cache, was the failure (see
#     docs/ac922-prefill-shaping.md 10.4).
#
# It runs on cards 2,5 against port 8097 with a private tier directory, rm -rf'd
# before each boot, so neither the production tier nor boot order can leak in.
cd /data/work/legion || exit 1
export LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
TOOLS=/data/work/legion-src-tier/tools/ac922
PY=python3
CARDS=${JS_CARDS:-2}
BPORT=${JS_PORT:-8097}
JS_GPUS=${JS_GPUS:-2,5}
RIDIR=/data/cache/conv-tier-joindev
OUT=/data/work/legion/join-smoke.summary
ENVF=/data/work/legion/lane-join-dev.env
: > "$OUT"
rm -f /data/work/legion/join-smoke.done

free_cards() {
    for _ in $(seq 1 45); do
        u=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader \
            | awk -F, -v w="$JS_GPUS" 'BEGIN{n=split(w,a,",");for(i=1;i<=n;i++)m[a[i]]=1} m[$1]{s+=$2} END{print s+0}')
        [ "${u:-99999}" -lt 600 ] && return 0
        sleep 4
    done
    echo "FAIL: cards $JS_GPUS still hold ${u} MiB" | tee -a "$OUT"; return 1
}

boot() { # $1 = extra argv for ticket 6, $2 = arm label
    echo "=== boot $2 '$1' $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
    {
        echo "source /data/work/legion/lane.env"
        echo "export LEGION_BIN=/data/work/legion/bin-join"
        echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $RIDIR --conv-disk-gib 128 $1\""
    } > "$ENVF"
    LEGION_LANE_ENV="$ENVF" ./legion-lane.sh "$CARDS" stop >>"$OUT" 2>&1
    free_cards || return 1
    rm -rf "$RIDIR"; mkdir -p "$RIDIR"
    local sl pid L
    sl=$(LEGION_PORT=$BPORT LEGION_LANE_ENV="$ENVF" ./legion-lane.sh "$CARDS" start 2>&1 | tee -a "$OUT")
    pid=$(printf '%s\n' "$sl" | sed -n 's/^start: pid \([0-9]*\).*/\1/p' | tail -1)
    L=$(printf '%s\n' "$sl" | sed -n 's/^start: .*log \(.*\)$/\1/p' | tail -1)
    [ -n "$pid" ] || { echo "FAIL: no pid" | tee -a "$OUT"; return 1; }
    for _ in $(seq 1 60); do
        curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok && break
        sleep 5
    done
    curl -s -m 3 "http://127.0.0.1:$BPORT/health" | grep -q ok \
        || { echo "FAIL: engine $pid never answered" | tee -a "$OUT"; return 1; }
    local CMD ndup
    CMD=$(tr '\0' ' ' <"/proc/$pid/cmdline")
    case "$CMD" in *"/data/cache/conv-tier-prod"*) echo "FAIL: argv points at the production tier" | tee -a "$OUT"; return 1 ;; esac
    ndup=$(printf '%s\n' "$CMD" | tr ' ' '\n' | grep -c '^--conv-disk$')
    [ "$ndup" = 1 ] || { echo "FAIL: $ndup --conv-disk flags" | tee -a "$OUT"; return 1; }
    if [ "$1" = "" ]; then
        case "$CMD" in *"--admit-prefix-wait-ms"*) echo "FAIL: OFF arm carries the flag" | tee -a "$OUT"; return 1 ;; esac
    else
        case "$CMD" in *"--admit-prefix-wait-ms 60000"*) ;; *) echo "FAIL: ON arm missing the flag" | tee -a "$OUT"; return 1 ;; esac
    fi
    echo "pid=$pid arm=$2 argv-asserts-passed" | tee -a "$OUT"
    grep -E "conv tier:" "$L" | tail -2 | tee -a "$OUT"
    SMOKE_LOG="$L" ARM_LABEL="$2" $PY - "$BPORT" <<'PY' >>"$OUT" 2>&1
import json, os, subprocess, sys
port = sys.argv[1]
arm = os.environ["ARM_LABEL"]
log = os.environ["SMOKE_LOG"]
r = subprocess.run([sys.executable, "/data/work/legion-src-tier/tools/ac922/det3.py"],
                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                   universal_newlines=True,
                   env=dict(os.environ, DETPORT=port))
print("det3[%s] rc=%d" % (arm, r.returncode))
lines = [l for l in r.stdout.splitlines() if l.strip()]
for l in lines: print(" ", l)
open("/data/work/legion/join-det-%s.txt" % arm, "w").write("\n".join(lines))
PY
    $PY "$TOOLS/forkarm.py" "JS$2" "$BPORT" 32768 4096 2 2 2>&1 | tee -a "$OUT"
    echo "log=$L" | tee -a "$OUT"
    grep -E "admission: yielding|hydrated|revive" "$L" | tail -6 | tee -a "$OUT"
    LEGION_LANE_ENV="$ENVF" ./legion-lane.sh "$CARDS" stop >>"$OUT" 2>&1
    sleep 5
}

boot "" OFF
boot "--admit-prefix-wait-ms 60000" ON

echo "=== verdict $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
$PY - <<'PY' >>"$OUT" 2>&1
import re
def shas(p):
    out = []
    for line in open(p):
        out += re.findall(r"\b[0-9a-f]{16}\b", line)
    return out
try:
    a = shas("/data/work/legion/join-det-OFF.txt")
    b = shas("/data/work/legion/join-det-ON.txt")
except OSError as e:
    print("SMOKE-INCOMPLETE: %s" % e); raise SystemExit
if not a:
    print("SMOKE-FAIL: no det shas captured")
elif a == b:
    print("CLAIM-2 PASS: the join binary with the flag ON answers the single-row corpus byte-identical to OFF (%d shas)" % len(a))
else:
    print("CLAIM-2 FAIL: flag ON moved the single-row output - the patch is not inert")
    print("  OFF:", a)
    print("  ON: ", b)
PY
echo "=== ALL DONE $(date -u +%H:%M:%S) ===" | tee -a "$OUT"
touch /data/work/legion/join-smoke.done
