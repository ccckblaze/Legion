#!/bin/bash
# Measure a cold storm on a boot that is already up, in a way that survives a dropped ssh session.
#
# darm.sh boots and measures in one shot; when the interactive session that started it dies mid-boot,
# the driver dies with it and the engine sits idle having never seen a POST (2026-12-09 d2: sum.txt
# stopped before the "up log" line, zero POST lines, four streams never arrived). This is the second
# half only, meant to be launched with setsid nohup, with its own pidfile so a supervisor can tell
# alive from dead.
#
#   usage: setsid nohup eval/dstorm.sh <arm-tag> > logs/dstorm-<arm-tag>.out 2>&1 &
set -uo pipefail
cd /data/work/legion || exit 2
PORT=${PORT:-8099}
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
OUT=/data/work/legion/f5
LOGD=/data/work/legion/logs
ARM=${1:?arm tag}
N=${2:-4}
WIN=${WIN:-262144}
GEN=${GEN:-256}
ARMDIR=$OUT/d-$ARM; mkdir -p "$ARMDIR"
SUM=$ARMDIR/sum.txt; PIDF=$ARMDIR/pid
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
echo $$ > "$PIDF"

ML=$(ls -t "$LOGD"/legion-4-*.log | head -1)
curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "NO-HEALTH $ML"; exit 1; }
POS=$(wc -l < "$ML")
say "arm=$ARM reusing boot log=$ML at line $POS (tier must be empty for a cold storm)"
export LB_URL="http://127.0.0.1:$PORT" LB_API_KEY=$KEY
export CS_SEED=${CS_SEED:-20261208} AB_TIMEOUT=${AB_TIMEOUT:-5400} CS_IGNORE_EOS=${CS_IGNORE_EOS:-1}
python3.11 eval/coldstorm.py "$WIN" "$N" "$ARM" "$GEN" >> "$SUM" 2>&1
RC=$?
ERRS=$(tail -1 "$LOGD/coldstorm-$ARM.jsonl" 2>/dev/null | sed -n 's/.*"errs": *\([0-9]*\).*/\1/p')
say "storm finished rc=$RC errs=${ERRS:-?}"
[ "$RC" = 0 ] || { say STORM-CRASH; exit 1; }
[ "${ERRS:-1}" = 0 ] || { say STORM-FAIL; exit 1; }
tail -n +$((POS+1)) "$ML" > "$ARMDIR/bootlog.log"
python3.11 - "$ARMDIR/bootlog.log" <<'PY' >> "$SUM" 2>&1
import re,sys,collections
keys=["veto_prefilling","veto_lend","veto_cache","veto_geometry","veto_shape","formed","starved_seq_steps","single_seq_steps","subgroup_steps"]
tot=collections.Counter(); bills=0; peak=0
for ln in open(sys.argv[1],errors="ignore"):
    if "decode window formation" not in ln: continue
    bills+=1
    for k in keys:
        m=re.search(k+r"=(\d+)",ln)
        if m: tot[k]+=int(m.group(1))
    m=re.search(r"max_decoding=(\d+)",ln)
    if m: peak=max(peak,int(m.group(1)))
print("BILL bills=%d peak_decoding=%d"%(bills,peak), {k:tot[k] for k in keys if tot[k]}, flush=True)
PY
[ "$(grep -o "BILL bills=[0-9]*" "$SUM" | tail -1)" = "BILL bills=0" ] && \
  say "WARN no formation bills - LEGION_DEBUG_STEP_TIMING not in effect on this boot"
python3.11 eval/deepprobe.py "$ARMDIR/bootlog.log" 100000 >> "$SUM" 2>&1
say "done"
