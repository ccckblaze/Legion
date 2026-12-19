#!/bin/bash
# p4pair: repeat the deciding arms of p4full2 inside their own boots, so a promotion does not rest
# on one sample each.
#
# 50.13o measured this box's within-boot decode spread at a few percent and its cross-boot spread
# larger, while the x3-vs-ds0mw gap it has to separate is itself only ~8% at C4. So: boot an arm,
# run the band ladder PASSES times (the tier is warm after the first, so a pass is minutes), take the
# median per band. Same conv-tier and the same seed as p4full2 - the numbers are comparable to that
# table line for line.
#
# env: P2P_ARMS (comma list, default control,ds0mw,x3), P2P_PASSES, P2P_BANDS, P2P_FORCE=1
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; PORT=8099; KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
OUT=f5; MID=qwen3.8-flash-next-test
WIN=${P2P_WIN:-262144}; DT=${P2P_DTOK:-400}; PASSES=${P2P_PASSES:-3}
export AGG_BANDS=${P2P_BANDS:-1,2,4}
CD=/data/cache/conv-tier-p4full
SUM=$OUT/p4p-$WIN.txt; AGG=$OUT/p4p-$WIN-agg.jsonl; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) P4P $*" | tee -a "$SUM"; }

declare -A SHAPE=(
  [control]="--spec-depth-stop 65536"
  [ds0mw]="--spec-depth-stop 0 --mtp-window 32768"
  [x3]="--spec-depth-stop 0 --mtp-window 32768 --spec-max-rows 8 --spec-gate-cost-model off")

mk(){ local arm=$1
  sed -e "s#--spec-depth-stop 65536#${SHAPE[$arm]}#" \
      -e "s#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk $CD#" lane.env > "lane-p4p-$arm.env"
  cat >> "lane-p4p-$arm.env" <<EOF
export LEGION_PORT=$PORT
export LEGION_HOST_BIND=127.0.0.1
export LEGION_DEBUG_STEP_TIMING=1
EOF
  grep -q "LEGION_PORT=$PORT" "lane-p4p-$arm.env" || { say "$arm PORT-INJECT-FAIL"; return 1; }; }

verdict(){ local arm=$1 lg=$2 pos=$3 pass=$4
  local seg err spill alive
  seg=$(tail -n +$((pos+1)) "$lg")
  err=$(echo "$seg" | grep -c "CUDA error\|panicked")
  spill=$(echo "$seg" | grep -c "out of VRAM for a step's compute buffer")
  alive=$(pgrep -f "serve.*--port $PORT" | head -1)
  say "$arm pass$pass verdict: alive=${alive:-DEAD} cuda_err=$err spill=$spill"
  [ -n "$alive" ] && [ "$err" = 0 ] && [ "$spill" = 0 ]; }

r5(){ bash -c 'cut=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
    awk -v c="$cut" "/request done/ && substr(\$0,1,19) >= c {n++} END{print n+0}" "$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)"'; }

arm(){ local arm=$1
  mk "$arm" || return 1
  LEGION_LANE_ENV="lane-p4p-$arm.env" "$LANE" 4 stop >/dev/null 2>&1; sleep 6
  LEGION_LANE_ENV="lane-p4p-$arm.env" "$LANE" 4 start > "$OUT/p4p-$arm.boot" 2>&1 || { say "$arm BOOT-FAIL"; return 1; }
  local lg; lg=$(ls -t logs/legion-4-*.log | head -1); local pos; pos=$(wc -l < "$lg")
  for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
  curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "$arm NO-HEALTH"; return 1; }
  say "$arm up log=$(basename $lg) shape=[${SHAPE[$arm]}]"
  export LB_API_KEY=$KEY AGG_URL="http://127.0.0.1:$PORT" AGG_MODEL=$MID AGG_OUT="$AGG" AGG_SEED=20261208
  local p
  for p in $(seq 1 "$PASSES"); do
    python3.11 eval/aggarm2.py "p4p-$arm-p$p" "$WIN" "$DT" >> "$SUM" 2>&1 || say "$arm pass$p agg ERR"
    verdict "$arm" "$lg" "$pos" "$p" || return 1
  done
  cp "$lg" "$OUT/p4p-$arm.mlog"; }

[ "${P2P_FORCE:-0}" = 1 ] || { say "prod req5m=$(r5)"; [ "$(r5)" != 0 ] && { say "ABORT: production is not quiet"; exit 5; }; }

ARMS=${P2P_ARMS:-control,ds0mw,x3}
for arm in ${ARMS//,/ }; do arm "$arm" || say "$arm ARM-FAIL"; done

python3.11 - "$AGG" <<'PY' | tee -a "$SUM"
import collections, json, statistics, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
by = collections.defaultdict(list)
for r in rows:
    by[(r["label"].split("-p4p-")[1].rsplit("-p", 1)[0], r["arm"])].append(r["agg_tg"])
print("arm        " + "".join("%9s" % b for b in ("C1", "C2", "C4")) + "   n")
for arm in dict.fromkeys(a for a, _ in by):
    line = "%-11s" % arm
    for band in ("C1", "C2", "C4"):
        v = by.get((arm, band))
        line += "%9s" % ("%.2f" % statistics.median(v) if v else "-")
    print(line + "   %d" % len(by.get((arm, "C4"), [])))
PY

./legion-lane.sh 4 stop >/dev/null 2>&1; sleep 8
bash eval/wprod.sh restore >> "$OUT/p4p.restore" 2>&1
say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"
say DONE
