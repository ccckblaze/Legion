#!/bin/bash
# f7 - the step-time model's own knobs: --itl-target with --pipeline-groups 1 (S66.12's next move).
#
# The step-size family (f5/f6) shrank EVERY step, so it paid the per-step tax on the storm's pure
# prefill and bought only rider sampling: t4096/t2048 lost A by 18-41 % and the drain by more.
# `--itl-target` is the same lever with the condition attached: slo_budget (lm.rs:10018) caps the
# prompt budget of a step ONLY while a decoding row is in it, and leaves the full max_batch_tokens
# when nothing decodes - a cold prompt alone runs as fast as without targets.
#
# The one obstacle is slo.rs:74: targets need whole steps, so --pipeline-groups must be 1. That is
# the price side of this probe, and it is why every arm also runs aggarm's warm C1/C2/C4 decode -
# groups>1 is what the 75-100 tok/s warm aggregate came from.
#
# Read per arm: C.queue vs production's 273.3-273.4 s, drain vs 549-586 s, A (95.8 s is the ceiling
# and must NOT move - that is the whole point versus t4096), C's cached_tokens surviving, the
# rider band (f4bill's tg-by-others: others>=2 at >= 15 is the pass criterion), and warm agg.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F7_PORT:-8097}
BIN=${F7_BIN:-/data/work/legion/bin-instr.new}
SUM=$OUT/summary-f7.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export LB_MODEL=qwen3.8-flash-next-test
export AGG_URL="http://127.0.0.1:$PORT"; export AGG_MODEL=qwen3.8-flash-next-test
export RT_TURNS=${RT_TURNS:-800000}; export RT_STORM=${RT_STORM:-3}
englog() { ls -t logs/legion-4-*.log 2>/dev/null | head -1; }
armflags() { case $1 in
    g1)      echo "--pipeline-groups 1" ;;
    g1i300)  echo "--pipeline-groups 1 --itl-target 300" ;;
    g1i100)  echo "--pipeline-groups 1 --itl-target 100" ;;
    g1i100t) echo "--pipeline-groups 1 --itl-target 100 --ttft-target 300000" ;;
    *) return 1 ;; esac; }
say "f7 start port=$PORT bin=$BIN sha=$(cat ${BIN}.sha 2>/dev/null | cut -c1-8)"
for arm in ${F7_ARMS:-g1 g1i300 g1i100}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  say "== $arm flags=[$flags]"
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(englog)
  say "  up log=$lg"
  grep -m1 -E "step budget from a step-time model|kv-admission is not supported" "$lg" | cut -c1-200 | sed 's/^/   /'
  timeout 2400 python3.11 eval/stormturn.py > "$OUT/$arm.p1" 2>&1
  say "  stormturn rc=$?"; sed 's/^/   /' "$OUT/$arm.p1" | tee -a "$SUM"
  timeout 1200 python3.11 eval/aggarm.py "f7-$arm" ${F7_AGG_WIN:-65536} ${F7_AGG_DOK:-300} > "$OUT/$arm.agg" 2>&1
  say "  aggarm rc=$?"; grep -E "^f7-$arm C|warm" "$OUT/$arm.agg" | sed 's/^/   /' | tee -a "$SUM"
  cp "$lg" "$OUT/$arm.log"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  grep "decode window formation" "$OUT/$arm.log" | tail -4 | sed 's/^/   /' | tee -a "$SUM"
  grep -E "itl|step-time|slo" "$OUT/$arm.log" | tail -8 | cut -c1-200 | sed 's/^/   /' | tee -a "$SUM"
  sleep 8
done
if [ "${F7_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore-f7" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore-f7" 2>/dev/null || tail -3 "$OUT/restore-f7")"
fi
say "f7 done"
