#!/bin/bash
# s79pair.sh <tag> [cards] - settle the S78/section-50 gap with the fixture that made §50.
#
# The same ruler read 90.7 aggregate on 2026-12-03 (S50, bin-ff, --spec-depth-stop 65536, window
# shape `piped/1/1 rows=1`) and 81.6 on 2026-12-10 (S78, bin-wallgate, --spec-depth-stop 0 plus
# --spec-max-batch 4, four rows in one window) - two unpaired changes, opposite directions, read
# with two different harnesses. This script re-runs the S50 fixture (aggbench fullc4: C=4,
# 260 076 tok/window, 2 048 gen, two passes, the second one warm) on the current binary twice,
# once at production's depth-stop 0 and once at 65536, and keeps each boot's window shape.
#
# Three outcomes, priced in docs/ac922-agent-storm-floor.md S78: ~91 with rows=1 -> the gap was
# the harness (rowcurve's fresh turn per row and 2 000-token bursts); ~91 with rows=4 -> the gap
# is the MTP config, S43 gets re-judged; ~82 -> 90.7 belonged to the 12-03 binary and S50's whole
# table has to be re-anchored on the current one.
#
# Lane discipline: production stopped first, loopback on a port nobody was told about, its own
# conv-tier shared by both arms so neither pays a cold tier build and both read the same tier
# state. Cross-boot comparison is allowed at this band (+-2%); do not compare the low bands here.
set -uo pipefail
D=/data/work/legion
TAG=${1:?usage: s79pair.sh <tag> [cards]}
CARDS=${2:-4}
PORT=${LEGION_PORT:-8095}
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" $D/lane.env | head -1)
OUT=$D/anchor
mkdir -p $OUT /data/cache/conv-tier-$TAG

boot() {
    local arm=$1
    local ENVF=$D/wb_$TAG-$arm.env
    {
        echo ". $D/lane.env"
        echo "export LEGION_PORT=$PORT"
        echo "export LEGION_HOST_BIND=127.0.0.1"
        echo "export LEGION_DECODE_WALL_SHARE=0"
        echo "export RUST_LOG=\"info,legion::engine::lm=debug\""
        if [ "$arm" = "b" ]; then
            echo 'export LEGION_EXTRA="$(echo "$LEGION_EXTRA" | sed "s#--spec-depth-stop 0#--spec-depth-stop 65536#")"'
        fi
        echo "export LEGION_EXTRA=\"\$(echo \"\$LEGION_EXTRA\" | sed 's#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk /data/cache/conv-tier-$TAG#')\""
    } > $ENVF
    LEGION_LANE_ENV=$ENVF $D/legion-lane.sh $CARDS restart | tail -2
    for i in $(seq 1 300); do
        curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
        sleep 5
    done
    curl -s -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 || { echo "S79-FAIL boot $arm never came up"; exit 1; }
}

passes() {
    local arm=$1
    local L
    L=$(ls -t $D/logs/legion-$CARDS-*.log | head -1)
    echo "[s79] arm=$arm log=$L argv_depth=$(tr '\n' ' ' < /proc/$(pgrep -f "bin-[a-z0-9.-]* serve")/cmdline | grep -oE '\-\-spec-depth-stop [0-9]+' | tail -1) $(date -Is)" | tee -a $OUT/s79_$TAG.log
    export LB_URL=http://127.0.0.1:$PORT LB_API_KEY=$KEY LB_MODEL=qwen3.8-flash-next-test
    for k in 1 2; do
        printf "[s79] "
        timeout 4200 python3.11 $D/tools/aggbench.py "$TAG-$arm-k$k" 4 260076 2048 $PORT "$L" | tee -a $OUT/s79_$TAG.jsonl
        sleep 2
    done
    grep -aE "request done|decode wall rounds" "$L" > $OUT/s79_${TAG}_$arm.engine
    python3.11 $D/eval/formationbill.py "$L" 2>/dev/null | sed -n '1,25p' | tee -a $OUT/s79_$TAG.log
}

for arm in a b; do
    echo "=== S79 ARM $arm $(date -Is) ===" | tee -a $OUT/s79_$TAG.log
    boot $arm
    passes $arm
    LEGION_LANE_ENV=$D/wb_$TAG-$arm.env $D/legion-lane.sh $CARDS stop | tail -1
done
echo "S79-DONE $TAG $(date -Is)" | tee -a $OUT/s79_$TAG.log
