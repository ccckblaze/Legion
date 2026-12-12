#!/bin/bash
# True-full-window promotion pair with concurrency guards, 4 cards, port 8099.
# Arms read the SAME prefixes through ONE conv-tier (aggarm2 stable seed): the first boot
# cold-prefills, the rest revive, so 5 arms cost about as much as 1.5.
#   WIN=262144 DTOK=400  -> full window; WIN=131072 -> the exact mid band.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; PORT=8099; KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
OUT=/data/work/legion/f5
MID=qwen3.8-flash-next-test; WIN=${WIN:-262144}; DT=${DTOK:-400}
CD=/data/cache/conv-tier-p4full
SUM=$OUT/p4f-$WIN.txt; : > "$SUM"
AGG=$OUT/p4f-$WIN-agg.jsonl
say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
mk(){ local arm=$1 extra=$2
  sed -e "s#--spec-depth-stop 65536#$extra#" \
      -e "s#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk $CD#" \
      lane.env > "lane-p4f-$arm.env"
  printf 'export LEGION_PORT=%s\nexport LEGION_HOST_BIND=127.0.0.1\n' "$PORT" >> "lane-p4f-$arm.env"
  grep -q "LEGION_PORT=$PORT" "lane-p4f-$arm.env" || { say "$arm PORT-INJECT-FAIL"; return 1; }
  say "$arm flags: $(grep -oE -- '--spec[a-z-]*[ =][^ -][^ ]*|--mtp-window [0-9]+' "lane-p4f-$arm.env" | tr '\n' ' ')"; }
greedy(){ local o=$1; : > "$o"
  for q in "What is 27 times 43? Reply with just the number." \
           "A train covers 96 km in 48 minutes. What is its speed in km/h? Reply with just the number." \
           "Explain in three short sentences why the sky is blue at noon and red at sunset." \
           "Write a haiku about NVLink." \
           "List the first 12 prime numbers, comma separated."; do
    curl -s -m 900 -H "x-api-key: $KEY" -H "Content-Type: application/json" \
      -d "{\"model\":\"$MID\",\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}],\"max_tokens\":200,\"temperature\":0}" \
      "http://127.0.0.1:$PORT/v1/chat/completions" -o "$o.one.json"
    python3.11 "$OUT/greedy_append.py" "$o" "$o.one.json"
  done
  sha256sum "$o" | awk '{print $1}'; }
arm(){ local arm=$1 extra=$2
  mk "$arm" "$extra" || return 1
  LEGION_LANE_ENV="lane-p4f-$arm.env" "$LANE" 4 stop >/dev/null 2>&1; sleep 5
  LEGION_LANE_ENV="lane-p4f-$arm.env" "$LANE" 4 start > "$OUT/p4f-$WIN-$arm.boot" 2>&1 || { say "$arm BOOT-FAIL"; tail -3 "$OUT/p4f-$WIN-$arm.boot" | tee -a "$SUM"; return 1; }
  for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
  curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "$arm NO-HEALTH"; return 1; }
  say "$arm up; greedy-sha=$(greedy "$OUT/p4f-$arm.greedy")"
  export LB_API_KEY=$KEY AGG_URL="http://127.0.0.1:$PORT" AGG_MODEL=$MID AGG_OUT="$AGG" AGG_SEED=20261208
  python3.11 eval/aggarm2.py "p4f-$arm" "$WIN" "$DT" >> "$SUM" 2>&1 || say "$arm agg ERR"
  cp "$(ls -t logs/legion-4-*.log | head -1)" "$OUT/p4f-$WIN-$arm.mlog"
  say "$arm residency: $(grep -aoE 'expert_cache_mib=[0-9.]+' "$OUT/p4f-$WIN-$arm.mlog" | tail -1)"; }
arm control "--spec-depth-stop 65536"
arm ds0mw   "--spec-depth-stop 0 --mtp-window 32768"
arm k2      "--spec-depth-stop 0 --mtp-window 32768 --spec-k 2"
arm mr12    "--spec-depth-stop 0 --mtp-window 32768 --spec-max-rows 12"
arm gcoff   "--spec-depth-stop 0 --mtp-window 32768 --spec-gate-cost-model off"
LEGION_LANE_ENV="lane-p4f-control.env" "$LANE" 4 stop >/dev/null 2>&1
say DONE
