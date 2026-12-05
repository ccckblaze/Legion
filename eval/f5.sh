#!/bin/bash
# f5 - the lever that actually governs a deep step: --long-batch-tokens, not --max-batch-tokens.
#
# S66.9's bisection said the big step is 74 % compute and 26 % link; S66.10's dead arms (c4096,
# c2048) say why: for a big prompt the step's budget is `long_batch.max(max_batch_tokens)`
# (lm.rs:9964), so --max-batch-tokens never touches it and both arms ran production's step
# (A 95.90 / 96.00 s, steps>3 s mean 6812 / 6677 ms against production's 6799).
#
# Compute is linear in the tokens in a step, so cutting --long-batch-tokens should cut the step
# nearly proportionally - and a shorter step is worth three things at once: a waiting turn's
# queue_ms (~ one step, S66.3), a riding row's decode rate (one sample per step, S66.9), and the
# granularity of eviction. Cost: prefill per token unchanged in bytes but the whole model's experts
# get staged once per micro-chunk, so smaller steps mean more staging passes (that is the link
# term) and more per-step overhead.
#
# Arms (production's binary, cards 0,1,3,4, port 8097, production stopped not firewalled; each arm
# gets a fresh boot and only pass 1 is used - S66.8's pass-order rule):
#   g4096   --long-batch-tokens 4096
#   g2048   --long-batch-tokens 2048
#   g2048p1 --long-batch-tokens 2048 --prefill-slots 1
#   ps1     --prefill-slots 1                      (the concurrency-only control)
#
# Read per arm: C.queue_ms vs production's 273.4 s, storm drain vs 585.3 s, steps>3 s mean vs
# 6799 ms, and whether C's prefix survived.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F5_PORT:-8097}
BIN=${F5_BIN:-/data/work/legion/bin-hgate}
mkdir -p "$OUT"; SUM=$OUT/summary.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export LB_MODEL=qwen3.8-flash-next-test
export RT_TURNS=${RT_TURNS:-800000}; export RT_STORM=${RT_STORM:-3}
englog() { ls -t logs/legion-4-*.log 2>/dev/null | head -1; }
argv_of() { local p; p=$(pgrep -f -- "serve.*--gpus 4" | head -1)
  [ -n "$p" ] && tr '\0' ' ' < "/proc/$p/cmdline" | grep -oE -- "--(long-batch-tokens|max-batch-tokens|long-pipeline-micro|prefill-slots) [0-9]+" | sort -u | tr '\n' ' '; }
armflags() { case $1 in
    g4096)   echo "--long-batch-tokens 4096" ;;
    g2048)   echo "--long-batch-tokens 2048" ;;
    g2048p1) echo "--long-batch-tokens 2048 --prefill-slots 1" ;;
    ps1)     echo "--prefill-slots 1" ;;
    *) return 1 ;; esac; }
say "f5 start port=$PORT bin=$BIN"
[ -f prod-state.sh ] || bash eval/wprod.sh snapshot > /dev/null
for arm in ${F5_ARMS:-g4096 g2048 ps1}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  say "== $arm flags=[$flags]"
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(englog)
  say "  up argv=[$(argv_of)]"
  timeout 2400 python3.11 eval/stormturn.py > "$OUT/$arm.p1" 2>&1
  say "  pass1 rc=$?"; sed 's/^/   /' "$OUT/$arm.p1" | tee -a "$SUM"
  cp "$lg" "$OUT/$arm.log"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  sleep 8
done
if [ "${F5_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore" 2>/dev/null || tail -3 "$OUT/restore")"
fi
say "f5 done"
