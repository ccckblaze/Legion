#!/bin/bash
# tworow-probe.sh - when two requests really do overlap, does the engine put them in one window?
#
# Why: the 2026-12-06 14:18 production boot bills 63,275 steps to `veto_shape` with `formed=2`, and
# under `--pipeline-min-group 1` `veto_shape` is by construction `groups_of(n, groups, 1) < 2`, i.e.
# `decoding.len() == 1` (src/engine/lm/pipe.rs:256-264, `groups_of` at :113). Two readings fit that
# log: the traffic never overlapped (the request intervals say so: in-flight >= 2 for 1.3 s of
# 5,018 s), or the engine holds two sequences and still never groups them. This probe makes the
# overlap explicit on dev cards, so the two readings separate.
#
# What counts as an answer: the pipelined path logs `piped round timing` and prodbill.py prints
# `seqs` per window. seqs=2 windows => grouping works and the production number is a workload fact.
# Only `decode step timing rows=1` with two requests in flight => the decode set is serialized above
# the shape rule, which is the defect.
#
# dev lane: cards 2,5 through legion-lane.sh (it pins CUDA_VISIBLE_DEVICES), loopback only, its own
# conv-tier dir, and a boot that must say `model loaded` before any request is sent.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=${OUT:-/data/work/logs/tworow}; mkdir -p "$OUT"
BIN=${BIN:-/data/work/legion/bin-moe.log.new}
LANE=${LANE:-/data/work/legion/lane.env.tworow}
PORT=${PORT:-8097}
[ -r "$LANE" ] || { cp lane.env "$LANE" && echo "export LEGION_BIN=$BIN" >> "$LANE"; }
KEY=$(bash -c "source $LANE >/dev/null 2>&1; printf %s \"\${LEGION_API_KEY:-}\"")
[ -n "$KEY" ] || { echo "no api key in $LANE" >&2; exit 3; }
# Short prompts on purpose: whether two decoding sequences share a window does not depend on window
# depth, and a 262K boot would fight production for the host tier and the memory controllers.
export LEGION_LANE_ENV=$LANE LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
export LEGION_CTX=${PROBE_CTX:-65536} LEGION_KV_VRAM=32768 LEGION_KV_HOST=131072
export LEGION_ARM="--conv-disk /data/cache/conv-tier-tworow --conv-disk-gib 32"
say() { echo "$(date +%F_%H:%M:%S) $*" | tee -a "$OUT/chain.log"; }
fire() { # fire <tag> <n> <chars> <maxtok>
  python3.11 - "$PORT" "$KEY" "$2" "$3" "$4" "$1" <<'PYEOF'
import json, sys, time, urllib.request, concurrent.futures as cf
port, key, n, chars, maxtok, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
UNIT = ("The depot board publishes a quarterly note on throughput and yard dwell, and every "
        "section repeats the same three measures so the note can be scanned in one pass. ")
FILL = (UNIT * 500)[:chars]
def ask(i):
    prompt = "%s\n\nItem %d: summarise the note in one line." % (FILL, i)
    body = json.dumps({"model": "qwen3.8-flash-next-test", "prompt": prompt,
                       "max_tokens": maxtok, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/v1/completions" % port, data=body,
        headers={"Authorization": "Bearer %s" % key, "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    u = d.get("usage", {})
    return (u.get("prompt_tokens", 0), u.get("completion_tokens", 0), time.time() - t0)
t0 = time.time()
with cf.ThreadPoolExecutor(n) as ex:
    out = list(ex.map(ask, range(n)))
wall = time.time() - t0
print(json.dumps({"tag": tag, "n": n, "ptok": [p for p, _, _ in out],
                  "ctok": [c for _, c, _ in out], "wall_s": round(wall, 2),
                  "agg_tps": round(sum(c for _, c, _ in out) / wall, 2),
                  "per_stream_tps": [round(c / w, 2) for _, c, w in out]}))
PYEOF
}
say "probe: bin=$BIN port=$PORT ctx=$LEGION_CTX"
./legion-lane.sh 2 start >"$OUT/start.out" 2>&1 || { say "start FAILED"; tail -20 "$OUT/start.out"; exit 4; }
LOG=$(ls -t /data/work/legion/logs/legion-2-*.log | head -1)
grep -aq "model loaded" "$LOG" || { say "REFUSED: boot has no 'model loaded' in $LOG"; tail -20 "$LOG"; exit 6; }
say "probe: log=$LOG"
fire two_8k_x2 2 8000 200 | tee "$OUT/two_8k_x2.json"
sleep 5
fire two_8k_x4 4 8000 200 | tee "$OUT/two_8k_x4.json"
sleep 5
fire deep_40k_x2 2 40000 150 | tee "$OUT/deep_40k_x2.json"
sleep 3
grep -aE "decode window formation|piped round timing" "$LOG" | tail -6 >"$OUT/formation.tail"
python3.11 tools/ac922/prodbill.py "$LOG" >"$OUT/prodbill.txt" 2>&1
./legion-lane.sh 2 stop >/dev/null 2>&1
say "probe: done"
sed -n '1,16p' "$OUT/prodbill.txt"
