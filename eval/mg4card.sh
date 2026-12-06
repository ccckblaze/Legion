#!/bin/bash
# mg4card.sh - the shape ladder on the real production geometry: `--pipeline-groups 4` with
# `--pipeline-min-group` 1 / 2 / 4, at C=2 and C=4.
#
# Why: §69.19 derived from `groups_of`/`group_sizes` (src/engine/lm/pipe.rs:112-124) that on four
# cards min-group 1 splits every count into groups of one sequence (n=2 -> [1,1], n=4 ->
# [1,1,1,1]) and only min-group 2 at n=4 gives rounds of two ([2,2]), while min-group >= 3 turns
# n=4 into a single whole step. The two-card probe (deepshape-probe.sh) priced rounds against the
# whole step at C=2 and got the *opposite* of the upstream comment's 2-V100 numbers (+36 % for
# rounds); this arm settles the four-card shape, where the C=4 comparison dev's groups=2 cannot
# make at all (there, min-group 1 and 2 are literally the same shape, which is why its x4 arms
# agreed to 1 %).
#
# Takes the production lane env wholesale (same ctx 262144, same flags) with three overrides: the
# min-group under test, a private conv-tier dir so every arm starts cold, and loopback on a port
# that is not 8090, so no live traffic can reach the arm. Run only when the production lane is idle.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=${OUT:-/data/work/logs/mg4card}; mkdir -p "$OUT"
BIN=${BIN:-/data/work/legion/bin-moe.log.new}
PORT=${PORT:-8099}
GEN=${GEN:-1200}
DEEP_PTK=${DEEP_PTK:-25000}
SHALL_PTK=${SHALL_PTK:-2000}
say() { echo "$(date +%F_%H:%M:%S) $*" | tee -a "$OUT/chain.log"; }

fire() { # fire <tag> <n> <ptok> <gen>
  PORT=$PORT KEY=$KEY python3.11 - "$2" "$3" "$4" "$1" <<'PYEOF'
import json, os, sys, time, urllib.request, concurrent.futures as cf
n, ptok, gen, tag = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
port, key = os.environ["PORT"], os.environ["KEY"]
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
print(json.dumps({"tag": tag, "n": n, "ptok": sorted({p for p, _, _, _ in out}),
                  "ctok": [c for _, c, _, _ in out],
                  "tg": sorted(round(t, 2) for _, _, t, _ in out),
                  "wall_s": round(wall, 2),
                  "agg_tps": round(sum(c for _, c, _, _ in out) / wall, 2),
                  "sum_stream_tg": round(sum(t for _, _, t, _ in out), 2),
                  "spread": (round(max(t for _, _, t, _ in out) /
                                   min(t for _, _, t, _ in out), 2) if out else None)}))
PYEOF
}

for MG in ${MGS:-1 2 4}; do
  lane="$OUT/lane.env.mg$MG"
  # only PIPE_MIN_GROUP and the binary change; LEGION_ARM appends a private conv-tier, and
  # legion-lane.sh:281-291 refuses to start if the resulting --conv-disk is another lane's
  sed -e "s/^export LEGION_PIPE_MIN_GROUP=.*/export LEGION_PIPE_MIN_GROUP=$MG/" lane.env > "$lane"
  printf 'export LEGION_BIN=%s\n' "$BIN" >> "$lane"
  KEY=$(bash -c "source $lane >/dev/null 2>&1; printf %s \"\${LEGION_API_KEY:-}\"")
  [ -n "$KEY" ] || { say "mg$MG: no api key"; break; }
  export LEGION_ARM="--conv-disk /data/cache/conv-tier-mg4-$MG --conv-disk-gib 64"
  say "mg$MG: booting (groups=4 min-group=$MG, port $PORT, conv-tier mg4-$MG)"
  export LEGION_LANE_ENV=$lane LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
  ./legion-lane.sh 4 start >"$OUT/start.mg$MG" 2>&1 || { say "mg$MG: start FAILED"; tail -20 "$OUT/start.mg$MG"; break; }
  log=$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)
  grep -aq "model loaded" "$log" || { say "mg$MG: REFUSED, no 'model loaded' in $log"; tail -20 "$log"; ./legion-lane.sh 4 stop >/dev/null 2>&1; break; }
  pid=$(cat logs/lane-4.pid 2>/dev/null || echo 0)
  tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | grep -oE -- "--pipeline-groups [0-9]+ --pipeline-min-group [0-9]+" | head -1 | tee -a "$OUT/chain.log"
  fire "mg${MG}_warm" 1 512 1 >/dev/null 2>&1
  fire "mg${MG}_${SHALL_PTK}_x2" 2 "$SHALL_PTK" "$GEN" | tee "$OUT/mg$MG.shall_x2.json"
  sleep 5
  fire "mg${MG}_${SHALL_PTK}_x4" 4 "$SHALL_PTK" "$GEN" | tee "$OUT/mg$MG.shall_x4.json"
  sleep 5
  fire "mg${MG}_${DEEP_PTK}_x2" 2 "$DEEP_PTK" "$GEN" | tee "$OUT/mg$MG.deep_x2.json"
  sleep 5
  fire "mg${MG}_${DEEP_PTK}_x4" 4 "$DEEP_PTK" "$GEN" | tee "$OUT/mg$MG.deep_x4.json"
  sleep 3
  grep -aE "decode window formation" "$log" > "$OUT/formation.mg$MG"
  python3.11 tools/ac922/prodbill.py "$log" > "$OUT/prodbill.mg$MG.txt" 2>&1
  ./legion-lane.sh 4 stop >/dev/null 2>&1
  say "mg$MG: done"
done
say "mg4card: all arms done"
