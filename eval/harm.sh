#!/bin/bash
# H arm: the aggregate a production boot would actually serve.
#
# The cold storm (rarm/darm) fires N brand-new full windows at once, which is the worst case the
# `can` gate in lm/pipe.rs allows: while any prompt is being read, no decode group forms. Production
# agent traffic is not that - most turns are a revival of a session the tier already holds, so the
# engine steps decode with nothing prefilling and the groups do form. Reporting only the storm number
# calls the worst case the baseline; reporting only the warm number hides the cost of a cold arrival.
# This arm measures the warm one on the production shape: fill N windows from one corpus family, then
# read C1/C2/C4 decode bands off the revivals, which is `aggarm2.py`.
#
# usage: harm.sh <arm> [n] [window] [decode-tokens]   env: H_BIN H_EXTRA H_ENVS H_CARDS H_PORT
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; PORT=${H_PORT:-8099}; CARDS=${H_CARDS:-4}
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
ARM=${1:-h1}; N=${2:-4}; WIN=${3:-262144}; DTOK=${4:-400}
CD=/data/cache/conv-tier-h-$ARM
HD=/data/work/legion/f5/h-$ARM; rm -rf "$HD"; mkdir -p "$HD"
SUM=$HD/sum.txt; say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
sed -e "s#--conv-disk [^ ]*#--conv-disk $CD#" -e "s#--conv-disk-gib [^ ]*#--conv-disk-gib 64#" lane.env > "lane-h-$ARM.env"
cat >> "lane-h-$ARM.env" <<EOF
export LEGION_PORT=$PORT
export LEGION_HOST_BIND=127.0.0.1
export LEGION_DEBUG_STEP_TIMING=1
${H_BIN:+export LEGION_BIN=$H_BIN}
export LEGION_EXTRA="\$LEGION_EXTRA ${H_EXTRA:-}"
EOF
[ -n "${H_ENVS:-}" ] && echo "$H_ENVS" >> "lane-h-$ARM.env"
rm -rf "$CD"; mkdir -p "$CD"
say "arm=$ARM PROD shape cards=$CARDS port=$PORT tier=$CD n=$N win=$WIN dtok=$DTOK"
LEGION_LANE_ENV="lane-h-$ARM.env" "$LANE" "$CARDS" stop >>"$SUM" 2>&1; sleep 5
LEGION_LANE_ENV="lane-h-$ARM.env" "$LANE" "$CARDS" start > "$HD/boot" 2>&1 || { say BOOT-FAIL; tail -8 "$HD/boot" | tee -a "$SUM"; exit 1; }
for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say NO-HEALTH; exit 1; }
ML=$(ls -t /data/work/legion/logs/legion-$CARDS-*.log | head -1); POS=$(wc -l < "$ML")
BPID=$(pgrep -f "serve.*--port $PORT" | head -1)
say "up log=$(basename $ML) line=$POS pid=$BPID bin=$(tr '\0' '\n' < /proc/$BPID/environ | grep -oE 'LEGION_BIN=[^ ]*') fused=$(grep -ac 'expert fused' "$ML")"
export AGG_URL="http://127.0.0.1:$PORT" LB_API_KEY=$KEY AGG_MODEL=qwen3.8-flash-next-test
export AGG_SEED=${AGG_SEED:-20261209} AGG_OUT="$HD/agg.jsonl"
python3.11 eval/aggarm2.py "$ARM" "$WIN" "$DTOK" >> "$SUM" 2>&1
sleep 3
ALIVE=$(pgrep -f "serve.*--port $PORT" | head -1)
ERRS=$(tail -n +$((POS+1)) "$ML" | grep -c "CUDA error")
LEND=$(tail -n +$((POS+1)) "$ML" | grep -c "expert cache lent to a long")
say "after: alive=${ALIVE:-DEAD} cuda_err=$ERRS lends=$LEND"
# The formation bill is the whole point: it says how many decode steps ran as a group instead of
# alone, and which veto took them. Without it a warm aggregate is just a number.
tail -n +$((POS+1)) "$ML" | grep "decode window formation" | tail -400 > "$HD/form.log"
python3.11 - "$HD/form.log" <<'PY' >> "$SUM" 2>&1
import re, sys, collections
tot = collections.Counter(); n = 0
for ln in open(sys.argv[1], errors="ignore"):
    n += 1
    for k in ("veto_prefilling","veto_lend","veto_cache","veto_geometry","veto_shape",
              "formed","single_seq_steps","subgroup_steps","starved_seq_steps","max_decoding"):
        m = re.search(k + r"=(\d+)", ln)
        if m: tot[k] += int(m.group(1))
print("FORM bills=%d" % n, {k: tot[k] for k in tot if tot[k]}, flush=True)
PY
say "HARM-DONE"
