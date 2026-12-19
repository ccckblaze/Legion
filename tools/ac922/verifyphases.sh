#!/bin/bash
# verifyphases.sh - render check for the engine-step-wall band on a live lane.
#
# The band needs a step *between* two /v1/stats polls, so a panel that is only ever polled
# while the lane idles legitimately shows "no step clock yet". To prove the new fields
# (lapped / unlapped / stage_busy) survive the wire, this sends one short completion and
# samples the collector during it. Not a benchmark: one request, ~40 tokens, no numbers are
# read from it.  The key is read from the collector's own environment (lane.env carries more
# than one key, and printing any of them is forbidden), and only its length is reported.
set -uo pipefail
ROOT=${LEGION_ROOT:-/data/work/legion}
PID=$(cat "$ROOT/panel.pid" 2>/dev/null)
[ -n "$PID" ] && kill -0 "$PID" 2>/dev/null || { echo "panel not running"; exit 1; }
E=$(tr '\0' '\n' < "/proc/$PID/environ")
K=$(printf '%s\n' "$E" | sed -n 's/^LB_API_KEY=//p')
LB=$(printf '%s\n' "$E" | sed -n 's/^LB_URL=//p')
PP=$(printf '%s\n' "$E" | sed -n 's/^PANEL_PORT=//p')
echo "lb=$LB panel=:$PP keylen=${#K}"
MODEL=$(curl -s -m 5 "$LB/v1/models" | python3.11 -c 'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])')
echo "model=$MODEL"
# TOKENS>40 keeps the lane busy for tens of seconds, which is what the acceptance read needs: the
# step band must show a *sustained* lapped ratio, not one polluted by the gaps of a 35-token burst.
TOKENS=${1:-40}
POLLS=${2:-8}
# CONC is the second thing the acceptance read needs, and the easy one to get wrong (#60.4b).
# The pipelined shape only forms with two or more decoding sequences: `groups_of(n, groups,
# min_group)` returns 0 for n = 1, so `step_piped` falls through to `Worker::step` and the round
# that #60.4b's laps sit in never runs. A single-stream run therefore measures the *old* shape -
# it is a valid render check, and no evidence at all about the laps. 2 is the minimum that forms.
CONC=${3:-1}
sample() {
  curl -s -m 3 "http://127.0.0.1:$PP/api/live" | python3.11 -c '
import sys, json
d = json.load(sys.stdin); l = d.get("last") or {}
p = l.get("phases")
if p is None:
    print("  phases: none (no step between polls)"); raise SystemExit
print("  wall_ms/step=%.2f lapped=%.3f unlapped=%.3f steps=%s stage_busy=%s"
      % (p["wall_us_step"] / 1000, p["lapped"], p["unlapped"], p["steps"],
         [round(x, 3) for x in p.get("stage_busy") or []]))
print("  " + "  ".join("%s=%.0fus" % (n, u) for n, u in zip(p["names"], p["us_step"])))
'
}
( for i in $(seq 1 "$POLLS"); do sleep 1.5; echo "[poll $i]"; sample; done ) &
SAMP=$!
sleep 0.5
for i in $(seq 1 "$CONC"); do
  curl -s -m 300 -H "Authorization: Bearer $K" -H 'content-type: application/json' \
    -o "/tmp/verifyphases-$i.json" -w "  stream $i: http=%{http_code} wall=%{time_total}s\n" \
    "$LB/v1/chat/completions" \
    -d "{\"model\":\"$MODEL\",\"max_tokens\":$TOKENS,\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 400, ten numbers per line. Nothing else.\"}]}" &
done
wait $SAMP
wait
python3.11 - "$CONC" <<'PY'
import json, sys
for i in range(1, int(sys.argv[1]) + 1):
    try:
        d = json.load(open("/tmp/verifyphases-%d.json" % i))
    except Exception as e:
        print("stream %d: no answer (%s)" % (i, e)); continue
    c = d["choices"][0]
    u = d.get("usage") or {}
    # No rate is read from this: the point is the shape the lane ran in, and an empty `content`
    # with finish_reason=length is normal for a thinking model on a small budget.
    print("stream %d: finish=%s completion_tokens=%s" % (i, c.get("finish_reason"),
                                                         u.get("completion_tokens")))
PY
