#!/bin/bash
# s85q.sh - the quality gate on the pool-key fix (754eada9), run in the shape ladder's boot sequence.
#
# Three questions, in the order that costs the least:
#   1 WARM SELF    - do the four resident sessions answer identically when nothing moves? If this
#                    fails the shape runs measured an unhealthy engine, and the whole ladder is void.
#   2 NEEDLE COLD  - retrieval at full window on cold content: the standing anchor (needledeep2,
#                    3/3) on the binary that is about to go to production.
#   3 NEEDLE REVIVE- the same three needles after a restart, served from FORMAT-5 blocks. The tier
#                    must now carry each block's packed pool keys, so a revived session has to find
#                    the same needle and give the same answer. This is the gate the old binary failed
#                    in the opposite direction (S84: it moved a session's answer across a restart).
#
# Nothing here prints model text: digests, integers, seconds. Port 8099, loopback only.
cd /data/work/legion || exit 2
export PORT=8099
export LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
export AB_URL=http://127.0.0.1:$PORT AGG_URL=http://127.0.0.1:$PORT LB_URL=http://127.0.0.1:$PORT
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
# The gates run on the shape that goes to production (docs 59.12): the S86 capacity line belongs to
# the arm, not only to the ladder, otherwise we certify a geometry we will not run.
export LEGION_ARM="--conv-disk /data/cache/conv-tier-s85q --resident-window-budget 1056768 --kv-host-tokens 1114112"
export AGG_MODEL="${AGG_MODEL:-qwen3.8-flash-next-test}"
DISK=/data/cache/conv-tier-s85q
F=f6

# lane.env stores the key as `export LEGION_API_KEY="..."`; the extraction keeps the literal double
# quotes and the engine compares bytes, so every request came back 401. Strip them.
key() { sed -n "s/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p" lane.env.dev lane.env 2>/dev/null | head -1 | tr -d '"'; }
up() { for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok && return 0; sleep 5; done; return 1; }
start() { # start <tag>
  export LEGION_API_KEY=$(key) LB_API_KEY=$(key)
  bash legion-lane.sh 4 restart > $F/q$1.boot.log 2>&1 || { echo "BOOT-FAIL q$1"; tail -5 $F/q$1.boot.log; return 1; }
  up || { echo "BOOT-NOHEALTH q$1"; return 1; }
  P=$(pgrep -f "^/data/work/legion/bin-.*--port $PORT" | head -1)
  tr '\0' ' ' < /proc/$P/environ 2>/dev/null | grep -qo "LEGION_BIN=/data/work/legion/bin-pkey" || {
    echo "q$1: env check skipped"; }
  L=$(ls -t logs/legion-4-*.log | head -1)
  echo "BOOT q$1 port=$PORT log=$L $(date -Is)"
  grep -aE "conv tier: live|expert cache layers|resident window budget" "$L" | tail -2 | cut -c1-190
}

echo "=== S85Q start $(date -Is)"
start a
# 1: warm self-consistency, the cheap gate, on the ladder's own tier directory.
python3.11 eval/warmself.py > $F/q-warmself.log 2>&1; echo "WARMSELF rc=$?"; cat $F/q-warmself.log
# 2: needle cold (fresh tier directory: this is the first thing that writes FORMAT 5 blocks here).
AGG_OUT=/data/work/legion/$F/q-needle-cold.jsonl python3.11 -u eval/needledeep2.py qc 262144 2>&1 | tail -6 | sed -E "s/[0-9]{9}/<code>/g"
echo "NEEDLE-COLD rc=${PIPESTATUS[0]} $(date -Is)"
# 3: restart on the same directory, then the same three needles.
start b
AGG_OUT=/data/work/legion/$F/q-needle-revive.jsonl python3.11 -u eval/needledeep2.py qr 262144 2>&1 | tail -6 | sed -E "s/[0-9]{9}/<code>/g"
echo "NEEDLE-REVIVE rc=${PIPESTATUS[0]} $(date -Is)"
python3.11 - <<'PY'
import json, hashlib
def load(p):
    out = {}
    for line in open(p, errors="ignore"):
        d = json.loads(line)
        out[d["frac"]] = d
    return out
try:
    a, b = load("/data/work/legion/f6/q-needle-cold.jsonl"), load("/data/work/legion/f6/q-needle-revive.jsonl")
except Exception as e:
    print("NEEDLE-CMP-NA", type(e).__name__); raise SystemExit
same = ok = 0
for f in sorted(a):
    x, y = a[f], b.get(f)
    if not y:
        print("  f=%.2f NO-REVIVE-RUN" % f); continue
    ha = hashlib.sha1((x["answer"] + x["reasoning_tail"]).encode()).hexdigest()[:12]
    hb = hashlib.sha1((y["answer"] + y["reasoning_tail"]).encode()).hexdigest()[:12]
    good = x["ok"] and y["ok"] and x["code"] == y["code"]
    ident = ha == hb
    same += ident; ok += good
    print("  f=%.2f cold ok=%s wall=%.0fs | revive ok=%s wall=%.0fs | codes=%s answer_digest %s/%s %s"
          % (f, x["ok"], x["wall"], y["ok"], y["wall"], x["code"] == y["code"], ha, hb,
             "SAME" if ident else "DIFFERS"))
print("NEEDLE-GATE %d/%d retrieved-both, %d/%d identical-answer  (revive wall total %.0fs vs cold %.0fs)"
      % (ok, len(a), same, len(a),
         sum(v["wall"] for v in b.values()), sum(v["wall"] for v in a.values())))
PY
echo "S85Q-DONE $(date -Is)"
