#!/bin/bash
# §49 P2 acceptance: loop x MTP must not change greedy outputs vs the same boot with --spec none.
# Two boots, cards 2,5, port 8098. Arm A = loop + mtp; arm B = loop + --spec none.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
ENV_A=/data/work/legion/lane-p2smoke.env
ENV_B=/data/work/legion/lane-p2smokeB.env
PORT=8098
KEY=sk-lm-dev-p2
OUT=/data/work/legion/f5; mkdir -p "$OUT"
SUM=$OUT/p2-smoke.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }

sed 's/--spec mtp --spec-draft [^"]*/--spec none/' "$ENV_A" > "$ENV_B"
grep -q -- "--spec" "$ENV_B" || echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --spec none\"" >> "$ENV_B"

MODEL_ID=""
resolve_model() { MODEL_ID=$(curl -s -m 10 -H "x-api-key: $KEY" "http://127.0.0.1:$PORT/v1/models" | python3.11 -c "import sys,json;print(json.load(sys.stdin)[\"data\"][0][\"id\"])" 2>/dev/null); say "model-id=$MODEL_ID"; }

ask() {  # ask <content> <maxtok> <outfile>
  curl -s -m 900 -H "x-api-key: $KEY" -H "Content-Type: application/json" \
    -d "{\"model\":\"$MODEL_ID\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":$2,\"temperature\":0}" \
    "http://127.0.0.1:$PORT/v1/chat/completions" -o "$3"
}

greedy_dump() {  # greedy_dump <outfile-prefix>
  local o=$1; : > "$o"
  for q in "What is 27 times 43? Reply with just the number." \
           "A train covers 96 km in 48 minutes. What is its speed in km/h? Reply with just the number." \
           "Explain in three short sentences why the sky is blue at noon and red at sunset." \
           "Write a haiku about NVLink." \
           "List the first 12 prime numbers, comma separated."; do
    ask "$q" 200 "$o.one.json"
    python3.11 - "$o" "$o.one.json" << PY
import json,sys
o,one=sys.argv[1],sys.argv[2]
try:
    d=json.load(open(one)); c=d["choices"][0]["message"].get("content") or ""
    n=d.get("usage",{}).get("completion_tokens",0)
except Exception as e:
    c,n="ERR "+str(e),0
open(o,"a").write("== %s\n%s\n" % (n,c))
PY
  done
  sha256sum "$o" | awk "{print \$1}"
}

boot_and_dump() {  # boot_and_dump <env> <label>
  local env=$1 label=$2 log sha
  LEGION_LANE_ENV="$env" "$LANE" 2 stop >/dev/null 2>&1
  sleep 3
  LEGION_LANE_ENV="$env" "$LANE" 2 start > "$OUT/p2-$label.boot" 2>&1 || { say "$label BOOT-FAIL"; tail -5 "$OUT/p2-$label.boot" | sed "s/^/  /" | tee -a "$SUM"; return 1; }
  for _ in $(seq 1 120); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q ok && break; sleep 5; done
  curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q ok || { say "$label NO-HEALTH"; tail -20 "logs/legion-2-$(date +%Y%m%d)-*.log" 2>/dev/null | tail -8 | sed "s/^/  /" | tee -a "$SUM"; return 1; }
  pid=$(cat logs/lane-2.pid 2>/dev/null)
  CMD=$(tr "\0" " " < "/proc/$pid/cmdline")
  say "$label up pid=$pid loop=$(echo "$CMD" | grep -c -- --loop) spec=$(echo "$CMD" | grep -oE -- "--spec( none| mtp)" | head -1)"
  log=$(ls -t logs/legion-2-*.log | head -1)
  if grep -qiE "looped core in a speculative" "$log"; then say "$label LOOP-MTP-REFUSED in log"; return 1; fi
  resolve_model || { say "$label no model id"; return 1; }
  sha=$(greedy_dump "$OUT/p2-$label.greedy")
  say "$label greedy-sha=$sha lines=$(grep -ac "^==" "$OUT/p2-$label.greedy") toks=$(grep -oE "^== [0-9]+" "$OUT/p2-$label.greedy" | awk "{s+=\$2} END {print s}")"
  t0=$(date +%s%N); ask "Count down from 3000 to 2800, one number per line, nothing else." 2200 "$OUT/p2-$label.long.json"; t1=$(date +%s%N)
  python3.11 - "$OUT/p2-$label.long.json" $(( (t1-t0)/1000000 )) << PY | tee -a "$SUM"
import json,sys
try:
    d=json.load(open(sys.argv[1])); u=d["usage"]; ms=int(sys.argv[2])
    tg=u["completion_tokens"]*1000.0/max(ms,1)
    print("%s longgen tok=%d ms=%d tg=%.2f" % (sys.argv[0].split("/")[-1], u["completion_tokens"], ms, tg))
except Exception as e: print("longgen ERR", e)
PY
  cp "$log" "$OUT/p2-$label.log"
  return 0
}

BINSRC=$(grep "^export LEGION_BIN=" "$ENV_A" | cut -d= -f2)
say "P2 smoke start bin=$BINSRC sha8=$(sha256sum "$BINSRC" 2>/dev/null | cut -c1-8)"
boot_and_dump "$ENV_A" mtp   || say "ARM-A incomplete"
LEGION_LANE_ENV="$ENV_A" "$LANE" 2 stop >/dev/null 2>&1
sleep 5
boot_and_dump "$ENV_B" nomtp || say "ARM-B incomplete"
LEGION_LANE_ENV="$ENV_B" "$LANE" 2 stop >/dev/null 2>&1
SA=$(grep " mtp greedy-sha" "$SUM" | head -1 | awk "{print \$3}")
SB=$(grep " nomtp greedy-sha" "$SUM" | head -1 | awk "{print \$3}")
if [ -n "$SA" ] && [ "$SA" = "$SB" ]; then say "P2-VERDICT: BITWISE-PASS loop+MTP == loop alone"; else say "P2-VERDICT: FAIL A=$SA B=$SB"; fi
