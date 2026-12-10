#!/bin/bash
# mix4q.sh - unattended storm-floor queue on lane 4: waits for the production lane to go quiet,
# takes the cards, runs the arms in order with an OOM sentinel, and hands the lane back.
#
# Why a queue and not a loop by hand (docs/ac922-agent-storm-floor.md): the arms each need ~8 min
# of the four cards, the cards are the production cards, and a step that grows the unstaged deep
# window's VRAM peak (--long-pipeline-micro up) can end in the ggml-cuda `cuMemCreate` abort
# instead of a number.  So every arm is bounded, checked for the abort, and the lane is restored
# whatever happens.
#
# usage: eval/mix4q.sh [tag1 [extra args...] -- tag2 [extra args...] ...]   (default: S4 -- S5)
# env:   IDLE_WAIT_MIN (default 60) quiet minutes required before taking the lane,
#        PROD_PORT (default 8090) the lane whose traffic gates us, FORCE=1 to skip the gate.
set -uo pipefail
D=/data/work/legion
PROD_PORT=${PROD_PORT:-8090}
IDLE_WAIT_MIN=${IDLE_WAIT_MIN:-60}
ARMS_FILE=$D/mix4q.arms

if [ -f "$ARMS_FILE" ] && [ "${1:-}" != "--no-file" ]; then
    : # arms read from the file: one "tag extra args" per line
else
    cat > "$ARMS_FILE" <<'EOF'
S4 --long-pipeline-micro 4096
S5 --long-pipeline-micro 4096 --prefill-slots 4
EOF
fi

prod_log() { ls -t $D/logs/legion-4-*.log 2>/dev/null | head -1; }

# The gate: no `request done` line on the production boot for IDLE_GATE seconds, and 8090 not
# answering (the user cut the traffic) - either is enough to take the lane.
quiet() {
    [ "${FORCE:-0}" = 1 ] && return 0
    curl -s -m 2 "http://127.0.0.1:$PROD_PORT/health" >/dev/null 2>&1 && {
        L=$(prod_log)
        [ -n "$L" ] || return 0
        local last now
        last=$(grep -a "request done" "$L" | tail -1 | cut -c1-19)
        [ -z "$last" ] && return 0
        now=$(date -u -d '5 minutes ago' +%Y-%m-%dT%H:%M:%S)
        [[ "$last" < "$now" ]] && return 0
        return 1
    }
    return 0
}

echo "MIX4Q-START $(date -Is)"
deadline=$(( $(date +%s) + IDLE_WAIT_MIN * 60 ))
while ! quiet; do
    [ $(date +%s) -ge $deadline ] && { echo "MIX4Q-ABORT production still busy $(date -Is)"; exit 1; }
    sleep 30
done

while read -r TAG REST; do
    [ -z "${TAG:-}" ] && continue
    echo "== arm $TAG [$REST] $(date -Is)"
    bash $D/eval/mix4.sh "$TAG" $REST
    # The sentinel: an OOM abort in the arm's own boot log is a verdict, not a retry.
    L=$(ls -t $D/logs/legion-4-*.log | head -1)
    if grep -aqE "cuMemCreate|CUDA error: out of memory" "$L"; then
        echo "MIX4Q-ABORT $TAG hit the VMM OOM abort ($L) - stopping the queue"
        grep -aE "cuMemCreate|out of memory" "$L" | tail -3 | cut -c1-160
        break
    fi
done < "$ARMS_FILE"

# Hand the lane back on the production defaults (a plain restart: no lane-env override).
echo "== restoring production lane $(date -Is)"
$D/legion-lane.sh 4 restart 2>&1 | tail -2
for i in $(seq 1 120); do
    curl -s -m 2 "http://127.0.0.1:$PROD_PORT/health" >/dev/null 2>&1 && break
    sleep 5
done
echo "MIX4Q-DONE $(date -Is) prod=$(curl -s -m 3 http://127.0.0.1:$PROD_PORT/health | head -c 40)"
