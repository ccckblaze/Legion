#!/bin/bash
# shape - one production boot per arm, one fixture pass each: what shortens the step actually helps?
#
# F4/S66.7 settled what the step is: a big prompt's step carries `chunk` prompt tokens cut into
# `chunk/micro` micro-chunks, and every micro-chunk stages the whole expert set (656.9 GB of a
# 74.2 GiB set for 8 micro-chunks, measured at 104 GB/s ~ the C2C figure). So
#
#     step_ms ~ chunk / micro x (expert set / C2C)      warm queue ~ step_ms      rider tg ~ 1/step_ms
#
# and the two ways to shrink it cost different things: micro up buys half the traffic per token but
# doubles the step's VRAM (which is why calib4 A1 lost 7.4 % of full-window sum_tg), while chunk down
# leaves bytes/token alone and costs only per-step overhead. The third shape is time itself: F4's
# single cold prompt ran 1854 tok/s while four in one window ran 1296 aggregate, so overlapping cold
# prefill buys nothing and lengthens the window every warm turn waits inside.
#
# Arms (production's own binary, cards 0,1,3,4, port 8097, production stopped not firewalled):
#   s_prod    production exactly as it runs                 (the reference, same pass index)
#   s_c4096   --max-batch-tokens 4096                       (chunk halved, micro untouched: no VRAM cost)
#   s_c2048   --max-batch-tokens 2048                       (chunk /4)
#   s_m2048   --long-pipeline-micro 2048                    (the one that pays VRAM)
#   s_ps1     --prefill-slots 1                             (serialize cold prefill)
#   s_c4096ps same two, combined
#
# One pass per arm: F4 showed pass 2 of the same boot runs A's cold prefill 1.7x slower than pass 1
# (95.9 s -> 164.8 s), so passes are not interchangeable and a cross-arm read must compare pass 1 to
# pass 1, each in a fresh boot. That makes each arm ~15 min and the sweep ~6 x 15.
#
#   SHAPES="s_c4096 s_c2048" eval/shape.sh          (SHAPE_RESTORE=0 leaves the last arm up)
set -uo pipefail
cd /data/work/legion || exit 2

OUT=/data/work/legion/shape
PORT=${SHAPE_PORT:-8097}
BIN=${SHAPE_BIN:-/data/work/legion/bin-hgate}
CARDS=${WPROD_CARDS:-4}
mkdir -p "$OUT"
RUN=$OUT/runs.txt
: > "$RUN"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$RUN"; }

export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"
export LB_MODEL=qwen3.8-flash-next-test
export RT_TURNS=${RT_TURNS:-800000}
export RT_STORM=${RT_STORM:-3}

englog() { ls -t logs/legion-$CARDS-*.log 2>/dev/null | head -1; }
argv_of() {
  local p; p=$(pgrep -f -- "serve.*--gpus $CARDS" | head -1)
  [ -n "$p" ] && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null |
    grep -oE -- "--(gpus|max-batch-tokens|long-pipeline-micro|long-micro-per-stage|prefill-slots) [0-9]+" |
    sort -u | tr '\n' ' '
}
armflags() {
  case $1 in
    s_prod)    echo "" ;;
    s_c4096)   echo "--max-batch-tokens 4096" ;;
    s_c2048)   echo "--max-batch-tokens 2048" ;;
    s_m2048)   echo "--long-pipeline-micro 2048" ;;
    s_ps1)     echo "--prefill-slots 1" ;;
    s_c4096ps) echo "--max-batch-tokens 4096 --prefill-slots 1" ;;
    *) return 1 ;;
  esac
}

say "shape start port=$PORT bin=$BIN turns=$RT_TURNS storm=$RT_STORM"
[ -f prod-state.sh ] || bash eval/wprod.sh snapshot | tee -a "$RUN"
for arm in ${SHAPES:-s_prod s_c4096 s_c2048 s_ps1}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "== $arm BOOT-FAIL"; tail -8 "$OUT/$arm.boot" | sed 's/^/   /' | tee -a "$RUN"; continue
  fi
  lg=$(englog)
  say "== $arm up argv=[$(argv_of)]"
  timeout 2400 python3.11 eval/stormturn.py > "$OUT/$arm.p1" 2>&1
  rc=$?
  say "   pass rc=$rc"; sed 's/^/   /' "$OUT/$arm.p1" | tee -a "$RUN"
  cp "$lg" "$OUT/$arm.log"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$RUN"
  grep -m1 -E "micro-chunks capped|spill|out of memory" "$lg" 2>/dev/null | cut -c1-200 | sed 's/^/   NOTE /' | tee -a "$RUN"
  sleep 8
done
if [ "${SHAPE_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore" 2>/dev/null || tail -3 "$OUT/restore")"
else
  say "SHAPE_RESTORE=0: leaving the last arm up on $PORT"
fi
say "shape done"
