#!/bin/bash
# p4ws: the wall-share ladder (docs/ac922-decode-window-anatomy.md 69.22). Same protocol as
# p4band2, but the arm dimension is LEGION_DECODE_WALL_SHARE: `ws45|<gate flags>` arms rewrite
# lane.env's share line to their own value. The gate line stays whatever lane.env carries, so the
# ladder runs on the promoted production shape.
#
# A name may carry the two shape gates as well: `ws90m8` sets LEGION_DECODE_WALL_MIN_ROWS=8,
# `ws90m8c300` also sets LEGION_DECODE_WALL_CAP_MS=300, and a bare `ws90` leaves both at whatever
# lane.env says. The share is swept, the gates are what a promote has to state, and S73 showed the
# two interact (share 90 at five rows costs warm turns; at eight rows it is the storm rescue), so
# a ladder that cannot name them cannot decide what production should run on.
# p4band: one measurement shape, any concurrency bands, any candidate binary - arms as arguments.
#
# p4pair.sh carries a fixed table of three gate shapes; this one exists because the next questions
# need combinations it cannot name: a candidate binary against a promoted shape, a band above 4 (the
# `--spec-max-batch` gate's own territory, src/spec/adaptive.rs:24-30), and a window short enough
# that eight full windows fit the resident budget (1310720 tokens: 10 x 131072, but only 5 x 262144).
#
# usage: eval/p4band.sh <window> <dtok> <bands> <passes> "<name>|<flag replacement>[|<bin>]" ...
#   the flag replacement is what `--spec-depth-stop 65536` in lane.env becomes for that arm, so an
#   arm that keeps production's gate is written with the same string.
# env: PB_FORCE=1 skips the quiet gate. Same conv-tier and seed as p4full2/p4pair, so the tables line
#   up; a first arm on a new window cold-prefills, the rest revive.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; PORT=${PB_PORT:-8099}; KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
OUT=f5; MID=qwen3.8-flash-next-test
WIN=${1:-131072}; DT=${2:-400}; BANDS=${3:-1,2,4,8}; PASSES=${4:-1}; shift 4 || true
CD=/data/cache/conv-tier-p4full
SUM=$OUT/p4w-$WIN-$BANDS.txt; AGG=$OUT/p4w-$WIN-$BANDS-agg.jsonl; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) P4B $*" | tee -a "$SUM"; }
export AGG_BANDS=$BANDS

arm(){ local spec=$1 name flags bin lg pos p
  IFS='|' read -r name flags bin <<<"$spec"
  REST=${name#ws}
  # Parameter expansion, not sed: the parse has to be the same on the box and on whatever shell a
  # person reads this from, and `\+` is a GNU-ism a BSD sed quietly answers nothing to.
  WS=${REST%%[!0-9]*}
  MR=""; CP=""
  case $REST in *m[0-9]*) t=${REST##*m}; MR=${t%%[!0-9]*} ;; esac
  case $REST in *c[0-9]*) t=${REST##*c}; CP=${t%%[!0-9]*} ;; esac
  [ -n "$WS" ] || { say "$name NAME-UNPARSED (want ws<share>[m<rows>][c<capms>])"; return 1; }
  sed -e "s#^export LEGION_DECODE_WALL_SHARE=.*#export LEGION_DECODE_WALL_SHARE=$WS#" \
      -e "s#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk $CD#" lane.env > "lane-p4w-$name.env"
  grep -q "LEGION_DECODE_WALL_SHARE=$WS" "lane-p4w-$name.env" || { say "$name WS-INJECT-FAIL"; return 1; }
  # Appended, not sed'd: lane.env has carried more than one share line since the promotes, and the
  # last export wins when the file is sourced, which is the only ordering a gate can rely on.
  if [ -n "$MR" ]; then
    { echo "export LEGION_DECODE_WALL_MIN_ROWS=$MR"; } >> "lane-p4w-$name.env"
    [ "$(bash -c ". lane-p4w-$name.env >/dev/null 2>&1; echo \${LEGION_DECODE_WALL_MIN_ROWS:-unset}")" = "$MR" ] \
      || { say "$name MR-INJECT-FAIL"; return 1; }
  fi
  if [ -n "$CP" ]; then
    { echo "export LEGION_DECODE_WALL_CAP_MS=$CP"; } >> "lane-p4w-$name.env"
    [ "$(bash -c ". lane-p4w-$name.env >/dev/null 2>&1; echo \${LEGION_DECODE_WALL_CAP_MS:-unset}")" = "$CP" ] \
      || { say "$name CP-INJECT-FAIL"; return 1; }
  fi
  if [ "$flags" = "keep" ]; then :; else
    sed -i -e "s#--spec-depth-stop 0 --mtp-window 32768 --spec-max-batch 4#$flags#" "lane-p4w-$name.env"
  fi
  grep -q "conv-tier-p4full" "lane-p4w-$name.env" || { say "$name CD-INJECT-FAIL"; return 1; }
  cat >> "lane-p4w-$name.env" <<EOF
export LEGION_PORT=$PORT
export LEGION_HOST_BIND=127.0.0.1
export LEGION_DEBUG_STEP_TIMING=1
${PB_RUST_LOG:+export RUST_LOG=$PB_RUST_LOG}
${bin:+export LEGION_BIN=$bin}
EOF
  grep -q "LEGION_PORT=$PORT" "lane-p4w-$name.env" || { say "$name PORT-INJECT-FAIL"; return 1; }
  LEGION_LANE_ENV="lane-p4w-$name.env" "$LANE" 4 stop >/dev/null 2>&1; sleep 6
  LEGION_LANE_ENV="lane-p4w-$name.env" "$LANE" 4 start > "$OUT/p4w-$name.boot" 2>&1 || { say "$name BOOT-FAIL"; tail -3 "$OUT/p4b-$name.boot" | tee -a "$SUM"; return 1; }
  lg=$(ls -t logs/legion-4-*.log | head -1); pos=$(wc -l < "$lg")
  for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
  curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say "$name NO-HEALTH"; return 1; }
  say "$name ws=$WS up bin=$(basename "${bin:-lane.env}") bands=$BANDS shape=[$flags]"
  export LB_API_KEY=$KEY AGG_URL="http://127.0.0.1:$PORT" AGG_MODEL=$MID AGG_OUT="$AGG" AGG_SEED=20261208
  for p in $(seq 1 "$PASSES"); do
    python3.11 eval/aggarm8.py "p4w-$name-p$p" "$WIN" "$DT" >> "$SUM" 2>&1 || say "$name pass$p agg ERR"
    local seg err spill
    seg=$(tail -n +$((pos+1)) "$lg")
    err=$(echo "$seg" | grep -c "CUDA error\|panicked"); spill=$(echo "$seg" | grep -c "out of VRAM for a step's compute buffer")
    say "$name pass$p verdict: alive=$(pgrep -f "serve.*--port $PORT" | head -1 || echo DEAD) cuda_err=$err spill=$spill rows=$(echo "$seg" | grep -oE 'max_decoding=[0-9]+' | awk -F= '{s+=$2} END{print s+0}')"
  done
  cp "$lg" "$OUT/p4w-$name.mlog"; }

if [ "${PB_FORCE:-0}" != 1 ]; then
  r5=$(bash -c 'cut=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
    grep "request done" "$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)" | grep -v "completion_tokens=1 " \
      | awk -v c="$cut" "/request done/ && substr(\$0,1,19) >= c {n++} END{print n+0}"')
  say "prod req5m=$r5"; [ "$r5" != 0 ] && { say "ABORT: production is not quiet"; exit 5; }
fi
for spec in "$@"; do arm "$spec" || say "$spec ARM-FAIL"; done
./legion-lane.sh 4 stop >/dev/null 2>&1; sleep 8
bash eval/wprod.sh restore >> "$OUT/p4w.restore" 2>&1
say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"
say DONE
