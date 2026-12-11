#!/bin/bash
# s85r.sh - finish the S85Q gate sequence on the boot it already made.
#
# s85q.sh died twice for harness reasons (the key came out of lane.env wrapped in literal double
# quotes -> 401; warmself.py seeded its result slot with None -> AttributeError). Both are fixed.
# The engine booted at 20:22 already carries the S86 capacity arm, and the cold needle run is
# already in flight, so instead of paying another 6-minute boot this chain joins the running
# process: gate 2 (already running), then gate 1 on the same boot, then the restart and gate 3.
# Order change is safe: gate 1 is self-consistency inside one boot; only gate 3 crosses the restart.
cd /data/work/legion || exit 2
export PORT=8099
export LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
export AB_URL=http://127.0.0.1:$PORT AGG_URL=http://127.0.0.1:$PORT LB_URL=http://127.0.0.1:$PORT
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
export LEGION_ARM="--conv-disk /data/cache/conv-tier-s85q --resident-window-budget 1056768 --kv-host-tokens 1114112"
export AGG_MODEL="${AGG_MODEL:-qwen3.8-flash-next-test}"
F=f6

key() { sed -n "s/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p" lane.env.dev lane.env 2>/dev/null | head -1 | tr -d '"'; }
up() { for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok && return 0; sleep 5; done; return 1; }
export LEGION_API_KEY=$(key) LB_API_KEY=$(key)

echo "=== S85R start $(date -Is)"
# 1. let the cold needle run that is already going finish, and watch it
while pgrep -f "needledeep2" >/dev/null 2>&1; do sleep 20; done
echo "--- gate 2 (cold) tail:"; tail -4 $F/q-needle-cold.jsonl 2>/dev/null | python3.11 -c 'import json,sys
for line in sys.stdin:
    try: d=json.loads(line)
    except Exception: continue
    print("  f=%s ok=%s wall=%.0fs code_len=%s digest=%s" % (d.get("frac"), d.get("ok"), d.get("wall",0), len(str(d.get("code",""))), str(d.get("answer_digest",""))[:12]))'
N=$(wc -l < $F/q-needle-cold.jsonl 2>/dev/null || echo 0)
[ "$N" -ge 3 ] || { echo "S85R-ABORT cold gate produced $N rows"; exit 1; }

# 2. gate 1 on the same boot
python3.11 eval/warmself.py > $F/q-warmself.log 2>&1; echo "GATE1-WARMSELF rc=$?"; tail -6 $F/q-warmself.log

# 3. restart on the same directory, then the same needles
bash legion-lane.sh 4 restart > $F/qr.boot.log 2>&1 || { echo "BOOT-FAIL revive"; tail -5 $F/qr.boot.log; exit 4; }
up || { echo "NOHEALTH revive"; exit 5; }
L=$(ls -t logs/legion-4-*.log | head -1)
echo "BOOT revive log=$L $(date -Is)"
grep -aE "conv tier: live|expert cache layers|resident window budget" "$L" | tail -3 | cut -c1-190
AGG_OUT=/data/work/legion/$F/q-needle-revive.jsonl python3.11 -u eval/needledeep2.py qr 262144 2>&1 | tail -6 | sed -E "s/[0-9]{9}/<code>/g"
echo "GATE3-REVIVE rc=${PIPESTATUS[0]} $(date -Is)"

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
echo "S85R-DONE $(date -Is)"
