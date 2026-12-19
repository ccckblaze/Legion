#!/bin/bash
# nvw2.sh - two phases in one card window, to close the two forks §63.16 left open.
#
#   phase S : one single cold deep stream   -> is a lone stream's decode window SM-busy ~1
#             (then the aggregate loss is the rider/sampling schedule) or ~0.1
#             (then it is the per-token expert fetch serializing: depth, not scheduling)?
#   phase C : the 4-stream cold storm        -> the shape the aggregate numbers are quoted for.
#
# Run it against a bench arm started by eval/wprod.sh bench (production stays down until restore).
# To price the routing gate, boot the arm with ENV:LEGION_DEBUG_GATE_SPLIT=1 and tag the run
# "gate"; compare `nvspan.py` whole-span required GB and the phase-S/C tg of the two tags.
#
# usage: eval/nvw2.sh <port> [tag]        (env: NVW2_WIN 131072, NVW2_GEN 300, NVW2_WAIT 60)
set -uo pipefail
cd /data/work/legion || exit 2
PORT=${1:?usage: eval/nvw2.sh <port> [tag]}
TAG=${2:-w$PORT}
WIN=${NVW2_WIN:-131072}
GEN=${NVW2_GEN:-300}
WAIT=${NVW2_WAIT:-60}
K=$(bash -c 'source lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT" LB_API_KEY="$K" LB_MODEL=qwen3.8-flash-next-test
export AGG_MODEL=qwen3.8-flash-next-test CS_SEED=$(date +%s)
mkdir -p f6
say() { echo "$(date +%H:%M:%S) $*"; }
idle() {  # wait until the engine reports nothing running and no /v1/stats-in-flight work
  local n=0
  while [ $n -lt 40 ]; do
    local g
    g=$(curl -s -m 5 -H "Authorization: Bearer $K" "$LB_URL/metrics" \
        | awk '/^legion_engine_(running|waiting)/ {s+=$2} END {print s+0}')
    [ "${g:-1}" = "0" ] && return 0
    sleep 5; n=$((n+1))
  done
  say "WARN still busy after 200 s"
}
phase() {  # phase <name> <n> <secs>
  local name=$1 n=$2 secs=$3 m s
  m=f6/nv-$TAG-$name-m.jsonl; s=f6/nv-$TAG-$name-s.jsonl
  rm -f "$m" "$s"
  say "$name: sampling, then S93_N=$n win=$WIN gen=$GEN"
  nohup python3.11 eval/nvsamp.py "$secs" 5 "$m" > /tmp/nvw2-$TAG-$name-m.log 2>&1 &
  local pm=$!
  nohup python3.11 eval/nvstats.py "$secs" 5 "$s" > /tmp/nvw2-$TAG-$name-s.log 2>&1 &
  local ps=$!
  S93_N=$n S93_GEN=$GEN python3.11 -u eval/s93storm.py "$TAG-$name" "$WIN" > "f6/nvw2-$TAG-$name.out" 2>&1
  say "$name: storm rc=$?, settling ${WAIT}s before the samplers stop"
  sleep "$WAIT"
  kill $pm $ps 2>/dev/null
  say "$name: $(wc -l < "$m") metric rows, $(wc -l < "$s") stats rows"
  say "$name nvspan : $(python3.11 eval/nvspan.py "$m" | tr '\n' ' ')"
  say "$name buckets: $(python3.11 eval/nvan5.py "$m" | tr '\n' '|')"
}
idle
phase S 1 $(( (WIN / 700 + GEN) * 2 ))
idle
phase C 4 900
say "DONE tag=$TAG  (artifacts: f6/nv-$TAG-{S,C}-{m,s}.jsonl, f6/nvw2-$TAG-*.out)"
