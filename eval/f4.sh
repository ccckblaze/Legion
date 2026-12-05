#!/bin/bash
# f4 - is production's warm-turn admission floor the prefill step? At the 4-card shape, unattended.
#
# S66.3: over a 5.8 h production boot, warm turns queued p50 7.29 s and 81.1 % of them landed in the
#   6-10 s band - a floor, not a tail - while the engine's own step timing put an 8192-12288-token
#   prefill step at 6.77-6.87 s and a decode step at 28.2 ms. Admission is decided only at step
#   boundaries (waiting.pop_fit), so a turn arriving mid-step waits out somebody else's prefill.
# S66.2 closed the capacity story: parking the pool to 99.7 % still admitted every turn in 1-9 ms.
# S66.4 named the knob: --long-pipeline-micro sets bytes/token = all-expert bytes x layers / micro, so
#   doubling micro should halve the step and therefore the floor. But micro was only ever certified on
#   the full-window tg side at 4 cards (1024: 97.8 vs 2048: 91.1, calib4 A1), never on the floor - and
#   the shape that measurement protects is the one the floor makes unreachable (that boot's streams
#   decoding at once: 1.00).
#
# Two arms, production's own binary and argv, cards 0,1,3,4, port 8097, production stopped rather
# than firewalled so its traffic cannot reach the arm:
#   f1024  production exactly as it runs
#   f2048  production + --long-pipeline-micro 2048 (last-wins over the lane's 1024; verified from argv)
# Fixture: eval/stormturn.py - one cold deep prompt, a quiet follow-up (B), the same follow-up 0.5 s
#   into a cold storm of RT_STORM more (C), and the follow-up again once it drains (D).
#
# Read per pass: C.queue_ms (the floor in the shape production actually runs). Read per arm:
#   tools/ac922/f4bill.py - warm queue, step_ms by chunk band, decode rows.
# S66.3 predicts f2048 ~ 0.5x f1024. A state-following micro is worth writing at <= 0.65x; if the
# floor does not move, it is not step-bound and the rider/lend path (S65) is the only lever left.
#
#   F4_ARMS="f1024 f2048" eval/f4.sh        (F4_RESTORE=0 keeps the arm up afterwards)
set -uo pipefail
cd /data/work/legion || exit 2

OUT=/data/work/legion/f4
PORT=${F4_PORT:-8097}
BIN=${F4_BIN:-/data/work/legion/bin-hgate}
CARDS=${WPROD_CARDS:-4}
mkdir -p "$OUT"
SUM=$OUT/summary.txt
: > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }

export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"
export LB_MODEL=qwen3.8-flash-next-test
export RT_TURNS=${RT_TURNS:-600000}
export RT_STORM=${RT_STORM:-2}

englog() { ls -t logs/legion-$CARDS-*.log 2>/dev/null | head -1; }
argv_micro() {
  local p; p=$(pgrep -f -- "serve.*--gpus $CARDS" | head -1)
  [ -n "$p" ] && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -oE -- "--long-pipeline-micro [0-9]+" | tail -1
}

armflags() {
  case $1 in
    f1024) echo "" ;;
    f2048) echo "--long-pipeline-micro 2048" ;;
    f3072) echo "--long-pipeline-micro 3072" ;;
    *) return 1 ;;
  esac
}

say "f4 start port=$PORT bin=$BIN sha=$(cat ${BIN}.sha 2>/dev/null | cut -c1-12) turns=$RT_TURNS storm=$RT_STORM"
[ -f prod-state.sh ] || bash eval/wprod.sh snapshot | tee -a "$SUM"

for arm in ${F4_ARMS:-f1024 f2048}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  say "== $arm flags=[$flags]"
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "  $arm BOOT-FAIL"; tail -10 "$OUT/$arm.boot" | sed 's/^/    /' | tee -a "$SUM"; continue
  fi
  lg=$(englog)
  say "  boot ok log=$(basename "$lg") argv: $(argv_micro)"
  grep -m1 -E "memory plan part=|expert_cache" "$lg" 2>/dev/null | cut -c1-200 | sed 's/^/    /' | tee -a "$SUM"
  : > "$OUT/$arm.passes"
  for p in 1 2; do
    say "  pass$p begin $(date -u +%H:%M:%S)Z"
    timeout 2400 python3.11 eval/stormturn.py > "$OUT/$arm.p$p" 2>&1
    rc=$?
    say "  pass$p rc=$rc"
    sed 's/^/    /' "$OUT/$arm.p$p" | tee -a "$SUM"
    echo "pass$p rc=$rc" >> "$OUT/$arm.passes"
    curl -s -m 8 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || say "  PASS$p-DEAD"
  done
  cp "$lg" "$OUT/$arm.log"
  say "  -- $arm billed:"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/    /' | tee -a "$SUM"
  sleep 10
done

# `bench` stops whatever holds the cards before booting the next arm, so the arms chain without
# touching production in between; it comes back once, here, from the snapshot.
if [ "${F4_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore" 2>/dev/null || tail -3 "$OUT/restore")"
else
  say "F4_RESTORE=0: leaving the last arm up on $PORT"
fi
say "f4 done"
