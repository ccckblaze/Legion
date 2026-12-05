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
#   m4096/m2048  long-batch + max-batch together   (run 3: mixed steps shrank, the storm body didn't)
#   a4096/a2048  --long-alone-tokens               (the step budget of pure-prefill steps - the storm's
#                                                  body - lm.rs:9924's decoding.is_empty() branch)
#   plain   production's argv, for a different F5_BIN (run 5: bin-instr's full formation bill)
#
# Run 1 verdict (f5/summary-run1.txt + forensics): the budget's shape was misread. In lm.rs
# `big` means a LENT step (9917: self.lent && !self.lent_short), and long_batch is picked per
# step kind (9924): a pure-prefill step uses --long-alone-tokens, a step that carries decode
# rows uses --long-batch-tokens. So g4096 DID cut the mixed steps: the storm ran 64 steps at
# [1023, 4096] p50 4572 ms where production ran [1023, 8192] p50 6807. What it bought:
# nothing. Mixed-step prefill fell 1355 -> 1138 tok/s (lead 8192->4096, the riders' 1024 rides
# unchanged, so every staged expert pass now spreads over 44 % fewer tokens) => storm drain
# 585 -> 637 s (+8.9 %), C queue 273 -> 325 s (+19 %), prefix lost 1/7 -> 2/7. The waiting
# turn's queue is backlog-bound (the budget gate won't admit it until the cold rows leave),
# not floor-bound - shortening the step it waits BEHIND does not shorten its wait. A unchanged
# (95.87 vs 95.78) because pure prefill runs at --long-alone-tokens, which this arm did not
# touch. m4096/m2048 below lower max_batch_tokens with it, so the short/early steps shrink too;
# ps1 is the eviction-duration lever S66.9 ranked first and no step-size arm substitutes it.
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
    m4096)   echo "--long-batch-tokens 4096 --max-batch-tokens 4096" ;;
    m2048)   echo "--long-batch-tokens 2048 --max-batch-tokens 2048" ;;
    a4096)   echo "--long-alone-tokens 4096" ;;
    a2048)   echo "--long-alone-tokens 2048" ;;
    plain)   echo "" ;;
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
