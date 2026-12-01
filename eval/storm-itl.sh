#!/bin/bash
# How long is one step while a cold storm runs? The engine already counts it.
#
# `legion_inter_token_latency_seconds` is a histogram of the gap a decode row waits between
# samples. Two /metrics snapshots around a cold storm give the gaps of that storm alone, so the
# lend step's length is measured rather than argued about. Numbers only, no model text.
#
# usage: storm-itl.sh [cards] [window] [streams] [gen] [tag]     (defaults: 2 65536 2 256 dev)
set -u
CARDS=${1:-2}; WIN=${2:-65536}; N=${3:-2}; GEN=${4:-256}; TAG=${5:-dev}
LANEDIR=${LANEDIR:-/data/work/legion}
EVALDIR=${EVALDIR:-$LANEDIR/eval}
PORT=$( [ "$CARDS" = 4 ] && echo 8090 || echo 8097 )
URL=http://127.0.0.1:$PORT
SCRATCH=$LANEDIR/logs/.storm-itl
cd "$LANEDIR" && source ./lane.env
snap() {
  curl -s -H "Authorization: Bearer $LEGION_API_KEY" $URL/metrics |
    awk '/^legion_inter_token_latency_seconds_(sum|count|bucket)/ || /^legion_engine_stage_busy_seconds/'
}
snap > "$SCRATCH.before.$$"
echo "=== storm: win=$WIN n=$N gen=$GEN url=$URL ==="
LB_URL=$URL LB_MODEL=qwen3.8-flash-next-test CS_SEED=${CS_SEED:-777001} \
  timeout 1800 python3 "$EVALDIR/coldstorm.py" "$WIN" "$N" "itl-$TAG" "$GEN"
snap > "$SCRATCH.after.$$"
python3 - "$SCRATCH.before.$$" "$SCRATCH.after.$$" <<'PY'
import re, sys
def load(p):
    d = {"sum": 0.0, "count": 0.0, "b": {}, "stage": {}}
    for line in open(p):
        m = re.match(r'legion_inter_token_latency_seconds_(sum|count)(?:\{[^]]*\})?\s+(\S+)', line)
        if m: d[m.group(1)] = float(m.group(2)); continue
        m = re.match(r'legion_inter_token_latency_seconds_bucket\{le="([^"]*)"\}\s+(\S+)', line)
        if m: d["b"][m.group(1)] = float(m.group(2)); continue
        m = re.match(r'legion_engine_stage_busy_seconds\{([^}]*)\}\s+(\S+)', line)
        if m: d["stage"][m.group(1)] = float(m.group(2))
    return d
a, b = load(sys.argv[1]), load(sys.argv[2])
ds, dc = b["sum"] - a["sum"], b["count"] - a["count"]
if dc <= 0:
    print("no ITL samples in the window - the storm did not decode"); sys.exit(1)
print("ITL samples=%d  sum=%.1f s  mean=%.1f ms" % (dc, ds, 1000 * ds / dc))
le = lambda k: float("inf") if k == "+Inf" else float(k)
keys = sorted(b["b"], key=le)
prev = 0.0
for k in keys:
    cum = b["b"][k] - a["b"].get(k, 0.0)
    share = 100.0 * (cum - prev) / dc
    lo = "0" if k == keys[0] else keys[keys.index(k) - 1]
    if share >= 0.5 or k == "+Inf":
        print("  in (%s, %s]: %.1f%% of steps" % (lo, k, share))
    prev = cum
print("stage busy delta (s):")
for k in sorted(b["stage"]):
    d = b["stage"][k] - a["stage"].get(k, 0.0)
    if d > 0.5: print("  %-46s %7.1f" % (k, d))
PY
rm -f "$SCRATCH.before.$$" "$SCRATCH.after.$$"
