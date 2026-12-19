#!/bin/bash
# R arm: the production shape, unchanged, on a candidate binary.
#
# darm.sh measures the X3 shape (prefill-slots 1, spec off, ...) because it was built to arbitrate a
# promotion. The crash in 50.13l is not an X3 artefact: it reproduces on exactly what lane.env boots,
# so the fix has to be judged on exactly that too - same budget (1310720), same reserve, same spec,
# only the binary and whatever R_ENVS/R_EXTRA add. An arm that passes here is a shape production can
# run; an arm that passes on X3 only says the patch works on a different machine shape.
#
# usage: rarm.sh <arm> [n-streams] [window]      env: R_BIN R_ENVS R_EXTRA N GEN
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
ARM=${1:-r1}; N=${2:-4}; WIN=${3:-262144}; GEN=${GEN:-256}
# R_CARDS lets the same arm run on the 2-card dev lane: a mechanism question (does a veto
# clear, does the window form) does not need production cards, and asking for them is how
# a measurement ends up restarting the thing it is meant to leave alone.
CARDS=${R_CARDS:-4}; PORT=${R_PORT:-8099}
CD=/data/cache/conv-tier-r-$ARM
ARMDIR=/data/work/legion/f5/r-$ARM; rm -rf "$ARMDIR"; mkdir -p "$ARMDIR"
SUM=$ARMDIR/sum.txt; say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
# R_BASE: which lane env the arm inherits. The production shape is the point of this fixture, but a
# mechanism question about one veto is cheap to ask on the dev lane, and the dev lane is a different
# file - booting the 4-card plan on 2 cards is how you find out the hard way that ctx and budget
# were tuned per card count.
BASE=${R_BASE:-lane.env}
sed -e "s#--conv-disk [^ ]*#--conv-disk $CD#" -e "s#--conv-disk-gib [^ ]*#--conv-disk-gib 32#" "$BASE" > "lane-r-$ARM.env"
cat >> "lane-r-$ARM.env" <<EOF
export LEGION_PORT=$PORT
export LEGION_HOST_BIND=127.0.0.1
export LEGION_DEBUG_STEP_TIMING=1
${R_BIN:+export LEGION_BIN=$R_BIN}
export LEGION_EXTRA="\$LEGION_EXTRA ${R_EXTRA:-}"
EOF
[ -n "${R_ENVS:-}" ] && echo "$R_ENVS" >> "lane-r-$ARM.env"
rm -rf "$CD"; mkdir -p "$CD"
say "arm=$ARM shape=$(basename $BASE) cards=$CARDS port=$PORT tier=$CD bin=${R_BIN:-lane.env-default} n=$N win=$WIN gen=$GEN"
say "arm env: $(tr '\0' '\n' < /proc/self/environ | grep -oE 'R_(BIN|EXTRA)=[^ ]*' | tr '\n' ' ')"
LEGION_LANE_ENV="lane-r-$ARM.env" "$LANE" "$CARDS" stop >>"$SUM" 2>&1; sleep 5
LEGION_LANE_ENV="lane-r-$ARM.env" "$LANE" "$CARDS" start > "$ARMDIR/boot" 2>&1 || { say BOOT-FAIL; tail -8 "$ARMDIR/boot" | tee -a "$SUM"; exit 1; }
for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say NO-HEALTH; exit 1; }
ML=$(ls -t "${LOGD:-/data/work/legion/logs}"/legion-$CARDS-*.log 2>/dev/null | head -1); ML=${ML:-$(ls -t /data/work/legion/logs/legion-$CARDS-*.log | head -1)}
POS=$(wc -l < "$ML")
BPID=$(pgrep -f "serve.*--port $PORT" | head -1)
say "up log=$ML line=$POS pid=$BPID bin=$(tr '\0' '\n' < /proc/$BPID/environ | grep -oE 'LEGION_BIN=[^ ]*')"
say "wiring: $(tr '\0' '\n' < /proc/$BPID/environ | grep -oE 'LEGION_NVFP4_(STAGE|FUSED|CACHE)=[0-9]' | tr '\n' ' ') fused_op=$(grep -ac 'expert fused' "$ML") budget=$(grep -oE 'budget=[0-9]+' "$ML" | tail -1) reserve_flag=$(tr '\0' '\n' < /proc/$BPID/environ | grep -c 'expert-cache-reserve')"
say "CUDA0 plan: $(grep -m1 -oE "part=CUDA0.*free_mib=[0-9]+" "$ML" | grep -oE "(expert_cache_mib|free_mib)=[0-9]+" | tr "\n" " ")"
export LB_URL="http://127.0.0.1:$PORT" LB_API_KEY=$KEY LB_MODEL=qwen3.8-flash-next-test
export CS_SEED=${CS_SEED:-20261208} AB_TIMEOUT=${AB_TIMEOUT:-7200}
python3.11 eval/coldstorm.py "$WIN" "$N" "$ARM" >> "$SUM" 2>&1
sleep 3
ALIVE=$(pgrep -f "serve.*--port $PORT" | head -1)
ERRS=$(tail -n +$((POS+1)) "$ML" | grep -c "CUDA error")
SPILL=$(tail -n +$((POS+1)) "$ML" | grep -c "out of VRAM for a step's compute buffer")
WINDOWS=$(tail -n +$((POS+1)) "$ML" | grep -c "waits for the restore's slot refill")
DEEPWIN=$(tail -n +$((POS+1)) "$ML" | grep -c "slot refill deep=true")
DONES=$(tail -n +$((POS+1)) "$ML" | grep -cE "request done prompt_tokens=2[0-9]{5}")
LEND=$(tail -n +$((POS+1)) "$ML" | grep -c "expert cache lent to a long")
HOLD=$(tail -n +$((POS+1)) "$ML" | grep -cE "blocked (a long prompt|through)|refill")
# `spill` is the memory plan being overrun (a step's compute buffer going to unified memory): the
# shape that ends in a `cuMemCreate` abort, and in an Xid 31 MMU fault when the reader survives.
# `windows`/`deepwin` say the refilling window opened at all - without them an arm that never raced
# looks the same as one whose cap held. A hung request shows as a low `deep_done`, never as a pass.
say "verdict: alive=${ALIVE:-DEAD} cuda_err=$ERRS spill=$SPILL deep_done=$DONES/$N lends=$LEND refill_windows=$WINDOWS deepwin=$DEEPWIN"
tail -n +$((POS+1)) "$ML" > "$ARMDIR/bootlog.log"
[ -n "$ALIVE" ] && [ "$ERRS" = 0 ] && [ "$DONES" = "$N" ] && say "RARM-PASS" || say "RARM-FAIL"
