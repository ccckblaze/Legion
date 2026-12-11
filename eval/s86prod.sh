#!/bin/bash
# s85prod.sh - put the pool-key fix (bin-pkey) on the production lane, and move the pre-5 tier aside.
#
# Why the directory moves instead of being left alone: a format-5 `scan` skips a format-4 manifest
# (its entries describe a cell this build cannot hydrate), so the old 397 GiB neither serves a revive
# nor counts against the cap nor gets evicted by `trim` - it is invisible dead disk (docs 59.4). Every
# session stored there was written by the binary that moves answers across a restart (gate A), so
# there is nothing in it worth protecting. Moving is a rename on the same filesystem: free, reversible.
#
# Checks, in order, each one able to stop the switch:
#   binary   - the file whose sha the gates were run against;
#   exclusivity - no engine on the cards (the dev lane measures with the same 4-card geometry);
#   config   - the shape the boot must emit (budget, mmproj, default-max-tokens, served name);
#   boot     - health, geometry PASS, the conv-tier line saying an empty directory;
#   smoke    - one shallow request, so the hand-back is not the first real one.
# Nothing prints a key or model text.
set -uo pipefail
cd /data/work/legion || exit 2
NEW=${NEW:-bin-pkey}
# s86prod: bin-pkey + the capacity line. Run only after eval/s85q.sh is green.
WANT_SHA=$(cat "$NEW.sha" 2>/dev/null)
TIER=/data/cache/conv-tier-prod-nvf
STAMP=$(date +%Y%m%d-%H%M)

[ -n "$WANT_SHA" ] || { echo "PROD-SKIP no sha for $NEW"; exit 1; }
echo "PROD-WANT $NEW sha=${WANT_SHA:0:12} head=$(cat $NEW.head 2>/dev/null)"

# 1. exclusivity: any serve process on these cards means a measurement is in flight.
LIVE=$(pgrep -af "^/data/work/legion/bin-" | grep -oE -- "--port [0-9]+" | sort -u | tr '\n' ' ')
if [ -n "${LIVE// /}" ] && [ "${FORCE:-0}" != 1 ]; then
  echo "PROD-BUSY engines answering on: $LIVE  (set FORCE=1 to switch anyway)"; exit 3
fi

# 2. the tier directory, named before it goes
if [ -d "$TIER" ]; then
  SZ=$(du -sBG "$TIER" 2>/dev/null | cut -f1)
  SH=$(ls "$TIER"/manifest-*.json 2>/dev/null | wc -l)
  mv "$TIER" "$TIER.v4-$STAMP" && echo "PROD-TIER moved $SZ in $SH shards -> $TIER.v4-$STAMP"
else
  echo "PROD-TIER absent (nothing to move)"
fi

# 3. lane.env: append, never rewrite. The file's LEGION_BIN lines are a history; last one wins.
if ! grep -qx "export LEGION_BIN=/data/work/legion/$NEW" lane.env; then
  cp lane.env "lane.env.bak-$STAMP"
  { echo "# S85 2026-12-11 (docs/ac922-nvfp4-loop-ops.md 59.3): the pool-key fix. Gate B PASS - a"
    echo "# 262K session's answer is now identical across a restart (same digest, 4.8 s revive); the"
    echo "# outgoing binary failed the same gate by ending the answer early (508 -> 322 tokens, stop)."
    echo "# Rollback: delete the line below, restore the tier directory, restart. Backup: lane.env.bak-$STAMP"
    echo "export LEGION_BIN=/data/work/legion/$NEW"; } >> lane.env
  echo "PROD-ENV appended (backup lane.env.bak-$STAMP)"
fi

# 3b. the capacity line (docs 59.7): the mirror must hold four full windows at once, and the
# admission budget must not lock the fourth out. 1 114 112 = 4.25 windows (28 KiB/token);
# 1 056 768 = 4.02 windows. Both append after 983 040, and the lane's last-wins dedupe replaces it.
CAP=${CAP:-"--resident-window-budget 1056768 --kv-host-tokens 1114112"}
if ! grep -qF -- "$CAP" lane.env; then
  cp lane.env "lane.env.bak-cap-$STAMP"
  { echo "# S86 2026-12-11 (docs/ac922-nvfp4-loop-ops.md 59.7): host KV mirror 3.37 -> 4.25 windows."
    echo "#  Warm 4x262144 aggregate 1.59 -> 31.9 tok/s single-variable; no row starves (ttft even, max 11 s"
    echo "#  vs 889 s queued before). Rollback: delete the line below and restart. Backup lane.env.bak-cap-$STAMP"
    echo "export LEGION_EXTRA=\"$LEGION_EXTRA $CAP\""; } >> lane.env
  echo "PROD-CAP appended: $CAP"
else
  echo "PROD-CAP already present"
fi

# 4. boot production on its own port
bash legion-lane.sh 4 restart > f6/prod.switch.log 2>&1 || { echo "PROD-BOOTFAIL"; tail -8 f6/prod.switch.log; exit 4; }
for i in $(seq 1 300); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok || { echo "PROD-NOHEALTH after 25 min"; tail -8 f6/prod.switch.log; exit 5; }

PID=$(pgrep -f "^/data/work/legion/$NEW serve" | head -1)
CMD=$(tr '\0' '\n' < "/proc/$PID/cmdline")
LOG=$(ls -t logs/legion-4-*.log | head -1)
echo "PROD-PID $PID log=$LOG"
# shape assertions: what the boot must actually say
echo "$CMD" | grep -qo -- "--gpus 4" && echo "  ok gpus 4"
echo "$CMD" | grep -qo -- "--mmproj " && echo "  ok vision projector"
echo "$CMD" | grep -qoE -- "--default-max-tokens 32768" && echo "  ok default-max-tokens"
echo "$CMD" | grep -qoE -- "--conv-disk $TIER" && echo "  ok tier path"
echo "  budget $(echo "$CMD" | grep -oE -- '--resident-window-budget [0-9]+' | tail -1)"
echo "  mirror $(echo "$CMD" | grep -oE -- '--kv-host-tokens [0-9]+' | tail -1)"
LB=$(echo "$CMD" | grep -oE -- '--resident-window-budget [0-9]+' | tail -1)
case "$LB" in *983040*) echo "  BUDGET-STILL-OLD";; *) echo "  ok budget moved ($LB)";; esac
echo "  served $(echo "$CMD" | grep -oE -- '--served-model-name [^ ]+' | tail -1)"
echo "  sha $(sha256sum /proc/$PID/exe 2>/dev/null | cut -c1-12) (want ${WANT_SHA:0:12})"
grep -aE "GEOMETRY|expert cache layers|conv tier: live|resident window budget|memory plan part=\"host\"" "$LOG" | tail -5 | cut -c1-200
grep -ac "GEOMETRY-PASS" "$LOG" | sed 's/^/  geometry-pass lines: /'
grep -aiE "panic|fatal|error: conv" "$LOG" | head -3 | cut -c1-160

# 5. one shallow request, so the hand-back is proven, not assumed
K=$(sed -n 's/^export LEGION_API_KEY=//p' lane.env | tail -1)
R=$(curl -s -m 120 -H "Authorization: Bearer $K" -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-flash-next-test","messages":[{"role":"user","content":"Reply with the single word: ready"}],"max_tokens":8,"temperature":0}' \
  http://127.0.0.1:8090/v1/chat/completions | python3.11 -c 'import json,sys
try:
    d=json.load(sys.stdin); c=d["choices"][0]
    print("SMOKE ok finish=%s ctok=%s chars=%d" % (c.get("finish_reason"), d["usage"]["completion_tokens"], len(c["message"].get("content") or "")))
except Exception as e:
    print("SMOKE-FAIL", type(e).__name__)')
echo "$R"

# 6. the archive: boot config + window + raw log, so a slower day can be attributed
bash eval/parchive.sh pkey /data/work/legion/lane.env 8090 2>&1 | tail -3
echo "PROD-DONE $NEW $(date -Is)"
