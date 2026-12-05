#!/bin/bash
# f9 - production's own shape, measured for the record: does the 4-card lane hold 2 concurrent
# FULL windows, and what does it decode there (the number the deliverable is stated in)?
#
# Nothing is changed here: bin-hgate, production's argv, one boot. The point is a byte-exact
# full-window figure (fullwindow.py holds prompt_tokens + max_tokens == 262144 exactly, so "满窗"
# is not a percentage), plus the same boot's band table for the 65K/131K context points.
#
# Read: per-stream tg at C2 full window, the sum, whether every stream reached
# finish_reason=length, and the queue_ms tail the admission gate leaves.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F9_PORT:-8097}
BIN=${F9_BIN:-/data/work/legion/bin-hgate}
SUM=$OUT/summary-f9.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export LB_MODEL=qwen3.8-flash-next-test
export AGG_URL="$LB_URL"; export AGG_MODEL="$LB_MODEL"   # aggarm reads these, not LB_*
englog() { ls -t logs/legion-4-*.log 2>/dev/null | head -1; }
say "f9 start port=$PORT bin=$BIN sha=$(cat ${BIN}.sha 2>/dev/null | cut -c1-8)"
if ! bash eval/wprod.sh bench "$BIN" "$PORT" > "$OUT/f9.boot" 2>&1; then
  say "BOOT-FAIL"; tail -10 "$OUT/f9.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 3; fi
lg=$(englog); say "  up log=$lg"
grep -m1 -E "memory plan part=|resident window" "$lg" | cut -c1-200 | sed 's/^/   /'
for n in 2 4; do
  say "-- fullwindow run n=$n gen=512 total=262144"
  timeout 3600 python3.11 eval/fullwindow.py run --n $n --gen 512 --total 262144 > "$OUT/f9-fw$n" 2>&1
  say "   rc=$?"; sed 's/^/   /' "$OUT/f9-fw$n" | tee -a "$SUM"
  sleep 10
done
say "-- aggarm bands (65K, 131K)"
for w in 65536 131072; do
  timeout 1800 python3.11 eval/aggarm.py "f9-w$w" $w 300 > "$OUT/f9-agg$w" 2>&1
  say "   rc=$? win=$w"; grep -E "^f9-w$w C" "$OUT/f9-agg$w" | sed 's/^/   /' | tee -a "$SUM"
done
cp "$lg" "$OUT/f9.log"
python3.11 tools/ac922/f4bill.py "$OUT/f9.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
bash eval/wprod.sh restore > "$OUT/f9.restore" 2>&1
# The phase bill cannot wait for f8: it is the control every other arm is read against, and it
# needs no new fixture. One arm, production shape, stormturn only (the DEBUG lines are per step,
# and the warm aggregate under them is not the number we quote).
if [ "${F9_HOSTPROF:-1}" = 1 ]; then
  say "-- hand the lane to f8's hostprof arm, then back to production"
  F8_ARMS=hostprof bash eval/f8.sh 2>&1 | tee -a "$SUM"
fi
say "production: $(grep -m1 PROD-HEALTH "$OUT/f9.restore" 2>/dev/null || tail -3 "$OUT/f9.restore")"
say "f9 done"
