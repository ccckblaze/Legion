#!/bin/bash
# s86prod2.sh - hand production back on the NON-LOOP shape (docs/ac922-nvfp4-loop-ops.md 59.15):
# the loop tier carries a text-conditional empty-answer cliff at full window (final-fit needles
# 0/3, ignore_eos proves the answer is there), and x2_band showed a depth gate does not fix it.
# Steps: stop the dev 4-card boot -> back up lane.env -> disable the loop line -> swap the
# loop-format conv tier out -> boot 8090 with bin-pkey + the S86 capacity line -> shape asserts
# -> THE hand-back gate: replay the cliff text (f6/rp-fit-0.25.txt) on the prod boot itself:
# plain must answer non-empty. Nothing prints keys or model text.
set -uo pipefail
cd /data/work/legion || exit 2
NEW=bin-pkey
STAMP=$(date +%Y%m%d-%H%M)
LOOP_LINE='export LEGION_EXTRA="$LEGION_EXTRA --loop /data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2'
CAP="--resident-window-budget 1056768 --kv-host-tokens 1114112"
TIER=/data/cache/conv-tier-prod-nvf

# 0. exclusivity: the dev lane's 4-card boot (chain x2 arm) must be gone first
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev PORT=8099
bash legion-lane.sh 4 stop > f6/prod2.devstop.log 2>&1
sleep 8
unset LEGION_LANE_ENV PORT
pgrep -f "^/data/work/legion/bin-" | grep -qv $$ || true
if pgrep -af "^/data/work/legion/bin-" | grep -q serve; then
  echo "PROD2-BUSY an engine is still up: $(pgrep -af '^/data/work/legion/bin-' | head -1 | cut -c1-80)"; exit 3
fi

# 1. lane.env edit, with backup and an idempotence check
if grep -qF -- "$LOOP_LINE" lane.env; then
  cp lane.env "lane.env.bak-prod2-$STAMP"
  sed -i "s|^export LEGION_EXTRA=\"\$LEGION_EXTRA --loop |# DISABLED-PROD2-$STAMP (59.15 loop EOS cliff): export LEGION_EXTRA=\"\$LEGION_EXTRA --loop_disabled |" lane.env
  grep -qF -- "$LOOP_LINE" lane.env && { echo "PROD2-ENV sed did not take"; exit 3; }
  echo "PROD2-ENV loop line disabled (backup lane.env.bak-prod2-$STAMP)"
else
  echo "PROD2-ENV no active loop line (rollback already applied?)"
fi
grep -qxF "export LEGION_BIN=/data/work/legion/$NEW" lane.env || echo "export LEGION_BIN=/data/work/legion/$NEW" >> lane.env
if ! grep -qF -- "$CAP" lane.env; then
  echo "# S86 2026-12-11 (docs 59.7/59.12): 4.25-window mirror + budget, adopted on the ladder" >> lane.env
  echo "export LEGION_EXTRA=\"\$LEGION_EXTRA $CAP\"" >> lane.env
  echo "PROD2-CAP appended"
fi

# 2. tier: the loop-format disk is not hydratable by a non-loop boot (format discipline);
# move it aside whole (rename, reversible), the boot starts an empty tier
if [ -d "$TIER" ]; then
  SZ=$(du -sBG "$TIER" 2>/dev/null | cut -f1)
  mv "$TIER" "$TIER.loop-$STAMP" && echo "PROD2-TIER moved $SZ -> $TIER.loop-$STAMP"
fi

# 3. boot
bash legion-lane.sh 4 restart > f6/prod2.boot.log 2>&1 || { echo "PROD2-BOOTFAIL"; tail -8 f6/prod2.boot.log; exit 4; }
for i in $(seq 1 300); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok || { echo "PROD2-NOHEALTH"; tail -8 f6/prod2.boot.log; exit 5; }

PID=$(pgrep -f "^/data/work/legion/$NEW serve" | head -1)
CMD=$(tr '\0' ' ' < "/proc/$PID/cmdline")
LOG=$(ls -t logs/legion-4-*.log | head -1)
echo "PROD2-PID $PID log=$LOG"
echo "$CMD" | grep -qo -- "--loop " && echo "  PROD2-BAD loop flag still in argv" && exit 6
echo "$CMD" | grep -qoE -- "--spec-draft /data/models/LLM/legion-models/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" && echo "  ok shared-Q8 draft"
echo "  budget $(echo "$CMD" | grep -oE -- '--resident-window-budget [0-9]+' | tail -1)"
echo "  mirror $(echo "$CMD" | grep -oE -- '--kv-host-tokens [0-9]+' | tail -1)"
grep -ac "GEOMETRY-PASS" "$LOG" | sed 's/^/  geometry-pass lines: /'
grep -aE "conv tier: live|memory plan part=\"host\"" "$LOG" | tail -2 | cut -c1-190

# 4. the hand-back gate: the cliff text must answer on this shape
K=$(sed -n 's/^export LEGION_API_KEY=//p' lane.env | tail -1 | tr -d '"')
python3.11 - "$K" <<'PY'
import json, sys, time, urllib.request
key = sys.argv[1]
text = open("/data/work/legion/f6/rp-fit-0.25.txt").read()
def ask(extra):
    body = {"model": "qwen3.8-flash-next-test", "messages": [{"role": "user", "content": text}],
            "max_tokens": 512, "temperature": 0}
    body.update(extra)
    req = urllib.request.Request("http://127.0.0.1:8090/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + key})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=9000) as f:
        d = json.load(f)
    c = d["choices"][0]["message"]
    u = d["usage"]
    out = (c.get("content") or "") + (c.get("reasoning_content") or "")
    r = {"ptok": u["prompt_tokens"], "ctok": u["completion_tokens"], "cached": u.get("cached_tokens"),
         "hit648": "648717159" in out, "wall": round(time.time() - t0, 1)}
    print("PROBE", json.dumps(r), flush=True)
    return r
a = ask({})
b = ask({"ignore_eos": True}) if not a["ctok"] else None
verdict = "GO" if (a["ctok"] and a["hit648"]) else ("NO-GO-empty" if not a["ctok"] else "NO-GO-miss")
print("PROD2-NEEDLE", verdict)
PY
# 5. archive the boot (config + window + raw log)
bash eval/parchive.sh prod2-nonloop /data/work/legion/lane.env 8090 2>&1 | tail -2
echo "PROD2-DONE $NEW $(date -Is)"
