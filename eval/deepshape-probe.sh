#!/bin/bash
# deepshape-probe.sh - at C=2/C=4, do single-sequence rounds beat one whole step of many rows, and
# does the answer change with window depth?
#
# Why: pipe.rs:275-282 falls back to `Worker::step` (one whole step over every decoding sequence)
# only when `groups_of(n, groups, min_group) < 2`. Production is `--pipeline-groups 4
# --pipeline-min-group 1`, so groups_of = min(4, n) and `group_sizes` then hands every group one
# sequence until n reaches 8: a real C=2 or C=4 boot never puts two sequences in the same round.
# With `min_group=2` the same C=2 gives groups_of=1 -> one whole step of two rows (what the
# DEFAULT_MIN_GROUP comment prices at 75 against 70 tok/s on two V100s), while C=3 gives a whole
# step of three, which the same comment prices the *other* way (79 against 95). Both counts are
# measured here, shallow and deep, because the §69.17 production ledger can only be read once the
# shape penalty on this box is known.
#
# dev lane: cards 2,5 through legion-lane.sh (it pins CUDA_VISIBLE_DEVICES), loopback only, its own
# conv-tier dir, a boot that must say `model loaded`, and PIPE_MIN_GROUP rewritten inside the lane
# copy (lane.env is sourced by the script, so an exported value would be overwritten).
set -uo pipefail
cd /data/work/legion || exit 2
OUT=${OUT:-/data/work/logs/deepshape}; mkdir -p "$OUT"
BIN=${BIN:-/data/work/legion/bin-moe.log.new}
PORT=${PORT:-8098}
CTX=${PROBE_CTX:-65536}
say() { echo "$(date +%F_%H:%M:%S) $*" | tee -a "$OUT/chain.log"; }

# NOTE on the fixture: the same one-line-summary prompt that tworow-probe.sh used stops at 130-330
# tokens, so two arms' decode phases barely overlap and the formation bill says nothing about depth.
# This one asks for a long inventory and pins `min_tokens` (a vLLM extension the server already
# parses, src/server/convert.rs:132-136), so every stream really decodes `gen` tokens and the
# overlap is the whole decode band. `tg` comes from the engine's own `timings.predicted_per_second`,
# the same field coldstorm.py reads, so it excludes each stream's prefill.
fire() { # fire <tag> <n> <ptok> <gen>
  PORT=$PORT KEY=$KEY python3.11 - "$2" "$3" "$4" "$1" <<'PYEOF'
import json, os, sys, time, urllib.request, concurrent.futures as cf
n, ptok, gen, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
port, key = os.environ["PORT"], os.environ["KEY"]
# ~3.26 chars/token on this corpus (coldstorm.py's measured coefficient); the trailing ask is
# what keeps the model generating for the full min_tokens instead of closing a summary early.
SENT = ("Entry %d: the brackish harbour ledger records %03d.%03d knots against a weathered "
        "quarry, filed twice by the nocturnal barometer and read back without amendment. ")
UNIT = "".join(SENT % (i, i % 1000, (i * 7) % 1000) for i in range(400))
FILL = (UNIT * 20)[:int(ptok * 3.262)]
def ask(i):
    prompt = FILL + "\n\nItem %d: now inventory every entry above, one line each, in order." % i
    body = json.dumps({"model": "qwen3.8-flash-next-test", "prompt": prompt,
                       "max_tokens": gen, "min_tokens": gen, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%s/v1/completions" % port, data=body,
        headers={"Authorization": "Bearer %s" % key, "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.load(r)
    u = d.get("usage", {}) or {}
    tm = d.get("timings", {}) or {}
    return (u.get("prompt_tokens", 0), u.get("completion_tokens", 0),
            tm.get("predicted_per_second") or 0.0, time.time() - t0)
t0 = time.time()
with cf.ThreadPoolExecutor(n) as ex:
    out = list(ex.map(ask, range(n)))
wall = time.time() - t0
print(json.dumps({"tag": tag, "n": n, "ptok": [p for p, _, _, _ in out],
                  "ctok": [c for _, c, _, _ in out],
                  "tg": [round(t, 2) for _, _, t, _ in out],
                  "wall_s": round(wall, 2),
                  "agg_tps": round(sum(c for _, c, _, _ in out) / wall, 2),
                  "sum_stream_tg": round(sum(t for _, _, t, _ in out), 2)}))
PYEOF
}

run_arm() { # run_arm <min-group> <label>
  local mg=$1 label=$2
  local lane="$OUT/lane.env.$label"
  sed "s/^export LEGION_PIPE_MIN_GROUP=.*/export LEGION_PIPE_MIN_GROUP=$mg/" lane.env > "$lane"
  printf 'export LEGION_BIN=%s\n' "$BIN" >> "$lane"
  local key; key=$(bash -c "source $lane >/dev/null 2>&1; printf %s \"\${LEGION_API_KEY:-}\"")
  [ -n "$key" ] || { say "$label: no api key in $lane"; return 3; }
  KEY=$key
  say "$label: $(grep -o 'PIPE_MIN_GROUP=[0-9]*' "$lane" | head -1) booting"
  export LEGION_LANE_ENV=$lane LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
  export LEGION_CTX=$CTX LEGION_KV_VRAM=32768 LEGION_KV_HOST=131072
  export LEGION_ARM="--conv-disk /data/cache/conv-tier-ds-$label --conv-disk-gib 32"
  ./legion-lane.sh 2 start >"$OUT/start.$label" 2>&1 || { say "$label: start FAILED"; tail -20 "$OUT/start.$label"; return 4; }
  local log; log=$(ls -t /data/work/legion/logs/legion-2-*.log | head -1)
  grep -aq "model loaded" "$log" || { say "$label: REFUSED, no 'model loaded' in $log"; tail -20 "$log"; return 6; }
  say "$label: log=$log"
  # self-proof the arm differs: the boot must carry the min-group we asked for
  if ! tr '\0' ' ' < /proc/$(cat logs/lane-2.pid 2>/dev/null || echo 0)/cmdline 2>/dev/null | grep -q -- "--pipeline-min-group $mg"; then
    say "$label: WARN argv does not show --pipeline-min-group $mg"
  fi
  # shallow C=2, shallow C=4, then deep C=2 (deep C=4 would want 4 x 30K of KV against a
  # 786432-token host tier on two cards, which is a memory arm, not a shape arm)
  fire "${label}_warm" 1 512 1 >/dev/null 2>&1
  fire "${label}_2k_x2"  2 2000  1200 | tee "$OUT/$label.2k_x2.json"
  sleep 5
  fire "${label}_2k_x4"  4 2000  1200 | tee "$OUT/$label.2k_x4.json"
  sleep 5
  fire "${label}_30k_x2" 2 30000 1200 | tee "$OUT/$label.30k_x2.json"
  sleep 5
  fire "${label}_30k_x4" 4 30000 500 | tee "$OUT/$label.30k_x4.json"
  sleep 3
  grep -aE "decode window formation" "$log" > "$OUT/formation.$label"
  grep -aE "piped round timing|decode step timing" "$log" > "$OUT/rounds.$label"
  python3.11 tools/ac922/prodbill.py "$log" > "$OUT/prodbill.$label.txt" 2>&1
  ./legion-lane.sh 2 stop >/dev/null 2>&1
  say "$label: done"
}

run_arm 1 mg1
run_arm 2 mg2
say "probe: all arms done"
