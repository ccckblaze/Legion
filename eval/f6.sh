#!/bin/bash
# f6 - the t arms: a pure-prefill step's budget is max(long-alone-tokens, long-batch-tokens,
# max-batch-tokens) (lm.rs:9924's alone.max(batch), then 9965's .max(max_batch_tokens)).
# F5 proved the family one knob at a time and each arm died on the max of the other two:
# m4096 left alone=262144; a4096 left batch=16384 (C.queue 273.35 s = production's 273.41 to
# 0.02 %). Only lowering all three can shrink the storm's body.
# Read per arm: A (1855 tok/s is the price ceiling), C.queue vs 273.4, drain vs 585.3,
# and C's cached_tokens surviving (the hard criterion).
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F6_PORT:-8097}
BIN=${F6_BIN:-/data/work/legion/bin-instr.new}
SUM=$OUT/summary-f6.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export LB_MODEL=qwen3.8-flash-next-test
export RT_TURNS=${RT_TURNS:-800000}; export RT_STORM=${RT_STORM:-3}
englog() { ls -t logs/legion-4-*.log 2>/dev/null | head -1; }
armflags() { case $1 in
    t4096) echo "--long-alone-tokens 4096 --long-batch-tokens 4096 --max-batch-tokens 4096" ;;
    t2048) echo "--long-alone-tokens 2048 --long-batch-tokens 2048 --max-batch-tokens 2048" ;;
    *) return 1 ;; esac; }
say "f6 start port=$PORT bin=$BIN"
for arm in ${F6_ARMS:-t4096 t2048}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  say "== $arm flags=[$flags]"
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(englog)
  say "  up log=$lg"
  timeout 2400 python3.11 eval/stormturn.py > "$OUT/$arm.p1" 2>&1
  say "  pass1 rc=$?"; sed 's/^/   /' "$OUT/$arm.p1" | tee -a "$SUM"
  cp "$lg" "$OUT/$arm.log"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  grep "decode window formation" "$OUT/$arm.log" | tail -6 | sed 's/^/   /' | tee -a "$SUM"
  sleep 8
done
if [ "${F6_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore-f6" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore-f6" 2>/dev/null || tail -3 "$OUT/restore-f6")"
fi
say "f6 done"
