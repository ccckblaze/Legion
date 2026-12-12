#!/bin/bash
# p4full2: arbitration of the speculative-decoding gates on the *current* production shape.
#
# p4full.sh (12-08) asked the same question on bin-b245 and died at its third arm - the full-window
# crash of 50.10 was still open then, so its k2/mr12/gcoff rows never landed. The binary moved twice
# since (unstgfit caps a deep prompt's unstaged step; STAGE=1/FUSED=1 got promoted), so the gate
# table has to be read again before lane.env can be re-anchored: production still boots
# `--spec-depth-stop 65536`, which on 4 cards means the deep band never drafts at all (50.9/50.12
# traced that value to a 2-GPU measurement, and 50.13b measured +47% C1 for opening it).
#
# One conv-tier for every arm and a stable seed (aggarm2): the first boot cold-prefills, the rest
# revive, so six arms cost about as much as two. Every arm also gets the crash counters, because an
# arm that "won" on tg while spilling compute buffers into unified memory is a boot away from a
# cuMemCreate abort (50.13l), and tg alone cannot see that.
#
# env: P2_FORCE=1 to take the lane with production traffic in the last 5 min,
#      P2_WIN / P2_DTOK to move the window band, P2_ARMS to name a subset.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; PORT=8099; KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
OUT=f5; MID=qwen3.8-flash-next-test
WIN=${P2_WIN:-262144}; DT=${P2_DTOK:-400}
CD=/data/cache/conv-tier-p4full          # keep p4full's 12-08 prefixes: a revive arm is the arm we compare
SUM=$OUT/p4f2-$WIN.txt; AGG=$OUT/p4f2-$WIN-agg.jsonl; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) P2 $*" | tee -a "$SUM"; }

gate(){ # production must be quiet before the lane is taken
  local r5; r5=$(bash -c '
    cut=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
    awk -v c="$cut" "/request done/ && substr(\$0,1,19) >= c {n++} END{print n+0}" "$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)"')
  say "prod req5m=$r5"
  [ "$r5" != 0 ] && [ "${P2_FORCE:-0}" != 1 ] && { say "ABORT: production is not quiet"; exit 5; }
  bash eval/wprod.sh snapshot | tee -a "$SUM"
}

mk(){ local arm=$1 extra=$2
  # sed the gate out of lane.env rather than rebuilding the argv: the arm must differ from
  # production by the flags named here and by nothing else.
  sed -e "s#--spec-depth-stop 65536#$extra#" -e "s#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk $CD#" lane.env > "lane-p2f-$arm.env"
  cat >> "lane-p2f-$arm.env" <<EOF
export LEGION_PORT=$PORT
export LEGION_HOST_BIND=127.0.0.1
export LEGION_DEBUG_STEP_TIMING=1
EOF
  grep -q "LEGION_PORT=$PORT" "lane-p2f-$arm.env" || { say "$arm PORT-INJECT-FAIL"; return 1; }
  say "$arm flags: $(grep -oE -- '--spec[-a-z]* [^ -][^ ]*|--mtp-window [0-9]+' "lane-p2f-$arm.env" | tr '\n' ' ')"; }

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

verdict(){ local arm=$1 lg=$2 pos=$3
  local seg alive err spill lend dwin bills
  seg=$(tail -n +$((pos+1)) "$lg")
  err=$(echo "$seg" | grep -c "CUDA error\|panicked")
  spill=$(echo "$seg" | grep -c "out of VRAM for a step's compute buffer")
  lend=$(echo "$seg" | grep -c "expert cache lent to a long")
  dwin=$(echo "$seg" | grep -c "slot refill deep=true")
  alive=$(pgrep -f "serve.*--port $PORT" | head -1)
  bills=$(echo "$seg" | grep -oE "subgroup_steps=[0-9]+|veto_lend=[0-9]+|veto_shape=[0-9]+|formed_steps=[0-9]+|peak_decoding=[0-9]+" | awk -F= '{s[$1]+=$2} END{for(k in s) printf "%s=%d ",k,s[k]}')
  say "$arm verdict: alive=${alive:-DEAD} cuda_err=$err spill=$spill lends=$lend deepwin=$dwin | $bills"
  [ -n "$alive" ] && [ "$err" = 0 ] && [ "$spill" = 0 ]; }

arm(){ local arm=$1 extra=$2
  mk "$arm" "$extra" || return 1
  LEGION_LANE_ENV="lane-p2f-$arm.env" "$LANE" 4 stop >/dev/null 2>&1; sleep 6
  LEGION_LANE_ENV="lane-p2f-$arm.env" "$LANE" 4 start > "$OUT/p4f2-$arm.boot" 2>&1 || { say "$arm BOOT-FAIL"; tail -3 "$OUT/p4f2-$arm.boot" | tee -a "$SUM"; return 1; }
  local lg; lg=$(ls -t logs/legion-4-*.log | head -1); local pos; pos=$(wc -l < "$lg")
  for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
  curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "$arm NO-HEALTH"; return 1; }
  say "$arm up log=$(basename $lg) mtpwin_ignore=$(grep -ac 'mtp.window.*ignored' "$lg") cache=$(grep -oE 'expert_cache_mib=[0-9.]+' "$lg" | tail -1)"
  say "$arm greedy-sha=$(greedy "$OUT/p4f2-$arm.greedy")"
  export LB_API_KEY=$KEY AGG_URL="http://127.0.0.1:$PORT" AGG_MODEL=$MID AGG_OUT="$AGG" AGG_SEED=20261208
  python3.11 eval/aggarm2.py "p2f-$arm" "$WIN" "$DT" >> "$SUM" 2>&1 || say "$arm agg ERR"
  verdict "$arm" "$lg" "$pos"
  cp "$lg" "$OUT/p4f2-$arm.mlog"; }

handback(){ ./legion-lane.sh 4 stop >/dev/null 2>&1; sleep 8
  bash eval/wprod.sh restore >> "$OUT/p4f2.restore" 2>&1
  say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"; }

gate
say "win=$WIN dtok=$DT tier=$CD ($(du -sh $CD 2>/dev/null | cut -f1))"
M0="--spec-depth-stop 0 --mtp-window 32768"
X3="$M0 --spec-max-rows 8 --spec-gate-cost-model off"
for spec in "control:--spec-depth-stop 65536" "ds0mw:$M0" "mr8:$M0 --spec-max-rows 8" \
            "x3:$X3" "gcoff:$M0 --spec-gate-cost-model off" \
            "dv:$X3 --spec-draft-vocab 65536"; do
  arm="${spec%%:*}"; extra="${spec#*:}"
  if [ -n "${P2_ARMS:-}" ]; then case ",$P2_ARMS," in *",$arm,"*) ;; *) continue;; esac; fi
  arm "$arm" "$extra" || say "$arm ARM-FAIL"
done
handback
say DONE
