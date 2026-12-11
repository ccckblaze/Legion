#!/bin/bash
# s85.sh - the revive gate on the pool-key fix, then the 4-card shape ladder on that same binary.
#
#   A  bin-tierwhy, fresh tier dir: cold prefill -> hash the answer; restart -> revive -> hash again.
#      A block written by this binary has no packed pool keys in it, so if the second hash moves,
#      the speed the cold tier buys is bought with the session's own history (#58.4's debt, in the open).
#   B  bin-pkey, same protocol: a block carries its keys, so the answer must survive the restart and
#      the revive must be seconds, not a re-prefill (checked on the log, not assumed).
#   C  bin-pkey, the shape ladder: budget = 4 full windows x groups {4,2,1}, two passes per boot so
#      pass 2 reads what pass 1 wrote. agg_real = sum(ctok)/span, read from the harness JSON.
#
# Loopback on the dev port; production stays down; each arm gets its own --conv-disk so a format
# bump never makes an older arm silently cold. Nothing here prints model text.
cd /data/work/legion || exit 2
export PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AB_URL=http://127.0.0.1:$PORT
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
F=f6

up() { for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok && return 0; sleep 5; done; return 1; }
setbin() { sed -i "s|^export LEGION_BIN=.*|export LEGION_BIN=/data/work/legion/bin-$1|" lane.env.dev; grep -m1 "^export LEGION_BIN" lane.env.dev; }
boot() { # boot <tag> <bin> <arm flags>
  setbin "$2"
  export LEGION_PORT=$PORT
  LEGION_ARM="$3" bash legion-lane.sh 4 restart > $F/$1.boot.log 2>&1 || { echo "BOOT-FAIL $1"; tail -5 $F/$1.boot.log; return 1; }
  up || { echo "BOOT-NOHEALTH $1 port=$PORT"; return 1; }
  # A lane that came up on somebody else's port measures nothing (and can take production's).
  A=$(pgrep -af "^/data/work/legion/bin-" | head -1)
  echo "$A" | grep -q -- "--port $PORT" || { echo "BOOT-WRONG-PORT $1: $(echo "$A" | grep -oE -- "--port [0-9]+")"; return 1; }
  echo "$A" | grep -qoE -- "--conv-disk [^ ]+ ($|[^-])" >/dev/null; echo "  serving on $PORT as $(echo "$A" | grep -oE "^ *[0-9]+ (/data/work/legion/)?bin-[a-z0-9]+")"
  L=$(ls -t logs/legion-4-*.log | head -1); echo "BOOT $1 bin=$2 arm=\"$3\" log=$L"
  grep -aE "conv tier: cache counts|conv tier: pool stage|live .* blocks .* foreign" "$L" | tail -2 | cut -c1-200
}
phase() { # phase <tag> <phase> <coldref>
  RV_OUT=/data/work/legion/$F/revive-$1.json RV_COLD=${3:-/dev/null} python3.11 eval/revivetext.py "$2" 2>&1 | tee -a $F/revive.log
  grep -aE "conv tier: hydrated|hydrate upload blocks=[0-9]{4}" "$L" | tail -2 | cut -c1-150
  grep -a "request done" "$L" | tail -1 | grep -oE "queue_ms=[0-9.]+|prefill_seconds=[0-9.]+|decode_tok_s=[0-9.]+" | paste - - -
}

DISKA=${DISKA:---conv-disk /data/cache/conv-tier-s85a}
DISKB=${DISKB:---conv-disk /data/cache/conv-tier-s85b}
DISKC=${DISKC:---conv-disk /data/cache/conv-tier-s85c}
echo "=== S85 start $(date -Is) $DISKA | $DISKB | $DISKC"

# A: the old binary, so the debt is measured and not argued about.
boot a1 tierwhy "$DISKA" && { RV_COLD_REF=none phase a1 cold; }
boot a2 tierwhy "$DISKA" && { phase a2 revive $F/revive-a1.json; }
python3.11 - <<'PY'
import json
try:
    a=json.load(open("/data/work/legion/f6/revive-a1.json")); b=json.load(open("/data/work/legion/f6/revive-a2.json"))
    print("GATE-A %s cold=%s/%ss revive=%s/%ss ttft %s->%s" % ("DIFFERS(bug)" if a["sha"]!=b["sha"] else "same",
          a["sha"], a["ttft"], b["sha"], b["ttft"], a["ttft"], b["ttft"]))
except Exception as e: print("GATE-A-NA", type(e).__name__)
PY

# B: the fix, same protocol.
boot b1 pkey "$DISKB" && { phase b1 cold; }
boot b2 pkey "$DISKB" && { phase b2 revive $F/revive-b1.json; }
python3.11 - <<'PY'
import json
try:
    a=json.load(open("/data/work/legion/f6/revive-b1.json")); b=json.load(open("/data/work/legion/f6/revive-b2.json"))
    ok = a["sha"]==b["sha"] and (a["ctok"] or 0)==(b["ctok"] or 0)
    print("GATE-B %s cold=%s/%ss revive=%s/%ss - revive must be seconds AND the same text"
          % ("PASS" if ok and (b["ttft"] or 9e9) < 120 else "FAIL", a["sha"], a["ttft"], b["sha"], b["ttft"]))
except Exception as e: print("GATE-B-NA", type(e).__name__)
PY

# C: the ladder on the fixed binary.
for G in 4 2 1; do
  echo "@@@@ SHAPE groups=$G $(date -Is)"
  bash eval/larm.sh 4 "p$G" "--resident-window-budget 1056768 --pipeline-groups $G $DISKC" "4 4"
done
echo "S85-DONE $(date -Is)"
