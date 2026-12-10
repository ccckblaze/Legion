#!/bin/bash
# The RAM-fill budget ladder, dev lane (docs/ac922-ssd-line-transfers.md 1, docs/ac922-loop-line-audit.md 3).
#
# A deep prompt lends the expert cache's VRAM to its KV; when the step gets the slots back, the
# bounded host tier refills the refilled layers' RAM slots over the following after-steps. Two
# knobs pace that ramp:
#   LEGION_DEBUG_RAM_FILL_LAYERS=n  layers planned per after-step (0 = all at once; default 8,
#                                   src/residency/experts.rs RAM_FILL_LAYERS)
#   LEGION_DEBUG_RAM_FILL_SYNC=1    the after-steps copy them itself instead of a thread on its
#                                   own copy stream
# Both are documented "Output does not change": this is a timing sweep, not a quality arm. What it
# buys is the ramp's area and the byte ledger the decode band prints next to it, so the refill
# window stops overlapping the rider window blindly.
#
# usage: ramfill.sh <bin> [arm ...]     arm = <label>:<layers>:<sync>; default the corners below
# env:   RF_PORT (8096) RF_TIER RF_PTOK (131072) RF_C (3) RF_GEN (200) RF_WIN (120)
E=/data/work/legion/eval; D=/data/work/legion/logs; ST=/tmp/ramfill.status
BIN=${1:?usage: ramfill.sh <bin> [arms]}; shift
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(L0S0:0:0 L8S0:8:0 L32S0:32:0 L8S1:8:1 L32S1:32:1)
PORT=${RF_PORT:-8096}; TIER=${RF_TIER:-/data/cache/conv-tier-ramfill}
PTOK=${RF_PTOK:-131072}; C=${RF_C:-3}; GEN=${RF_GEN:-200}; WIN=${RF_WIN:-120}
say(){ echo "$(date +%H:%M:%S) $*" | tee -a $ST; }
keyfor(){ for p in $(pgrep -f "[s]erve --model"); do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q -- "--port $PORT" || continue
    tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep ^LEGION_API_KEY= | head -1 | cut -d= -f2-
    return 0
  done; return 1; }

for A in "${ARMS[@]}"; do
  T=${A%%:*}; REST=${A#*:}; L=${REST%%:*}; S=${REST##*:}
  F=/tmp/ramfill-$T.env
  { echo '. /data/work/legion/lane-devnv.env'
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_EXTRA=\"--conv-disk $TIER --conv-disk-gib 128 --undeclared-tool-calls call\""
    echo "export LEGION_DEBUG_RAM_FILL_LAYERS=$L"
    echo "export LEGION_DEBUG_RAM_FILL_SYNC=$S"
    echo 'export RUST_LOG="$RUST_LOG,legion::residency::experts=debug"'
  } > $F
  say "== ARM $T layers=$L sync=$S bin=$(basename $BIN) $(sha256sum $BIN | cut -c1-12)"
  rm -rf $TIER; mkdir -p $TIER
  LEGION_LANE_ENV=$F /data/work/legion/legion-lane.sh 2 restart > $D/ramfill-boot-$T.log 2>&1
  ok=0
  for i in $(seq 1 40); do
    curl -s -m 5 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' && { ok=1; break; }
    sleep 10
  done
  [ $ok = 1 ] || { say "  BOOT-FAIL $T (see ramfill-boot-$T.log)"; continue; }
  L=$(ls -t $D/legion-2-*.log | head -1)
  K=$(keyfor); [ -n "$K" ] || { say "  NO-KEY $T"; continue; }
  # C concurrent deep cold prompts: the first holds a decode window while the others lend the
  # cache, so the ramp lands on top of live decoding (the shape the rider window is born in).
  cd $E
  LB_URL=http://127.0.0.1:$PORT LB_API_KEY=$K LB_MODEL=${RF_MODEL:-qwen3.8-flash-next-test} \
    LB_GEN=$GEN timeout 2400 python3 -u reburst.py $PTOK $C rf$T > $D/ramfill-$T.jsonl 2>&1
  say "  loaded: $(grep -ac 'request done' $L) requests, log $(basename $L)"
  RAMP_WINDOW=$WIN python3 $E/rampread.py $L 2>&1 | tee -a $ST | sed 's/^/  /'
done
say "== done"
