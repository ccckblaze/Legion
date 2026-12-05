#!/bin/bash
# f8 - what the 1480 ms is made of, and whether amortizing it buys the storm (S66.13/S67).
#
# 345 prompt-bearing step lines from f5/f6 fit step_ms = 1480 ms + 0.567 ms/token, i.e. every step
# pays ~1.5 s before its tokens cost anything, and the marginal rate is 1765 tok/s - exactly the
# solo cold prefill rate (A's 1855). Production's 8192-token steps therefore run at 1309 tok/s,
# 26 % under their own marginal rate, while roofline sits at 11 %: the fixed part is not bandwidth.
# f5/f6 only ever shrank the step, which multiplies that 1.5 s; nobody priced raising it.
#
# f7's itl arm localised the floor: with --itl-target the budget cannot go under one KV_BLOCK, and a
# block-sized step still took 1.07 s - the rider's 0.94 tg is 1/1.07, i.e. the fit's intercept, not
# the token count. So the storm's aggregate is bounded by a per-step constant that no step SIZE knob
# can touch (t4096/t2048 proved shrinking multiplies it). These arms keep production's shape
# (--pipeline-groups 4, C.queue 273.4 s / drain 585.3 s / A 95.8 s to compare against) and ask, one
# variable at a time, what the constant is and whether spreading it over more tokens wins:
#   big16k  --max-batch-tokens 16384 --long-pipeline-micro 8192
#           a deep step's rows: row 1 is capped by the ring at 8192, row 2 by `ride` = micro (1024),
#           so the step holds 9216 tokens and pays 1480 + 0.567*9216 = 6.7 s. With micro raised to
#           8192 both rows take their ring cap: 16384 tokens in ~10.8 s = 1522 tok/s, +16 % on the
#           storm, WITHOUT touching the decode-side shape that micro 2048 was rejected for (S66.8).
#           VRAM is the risk (the compute buffer, the 500 shape) - a boot that dies is an answer.
#   grid16k  = big16k + --prompt-step-grid 8192
#           the same big steps, cut on the grid, so a prompt alone keeps 8192-step bits: the
#           quality-side version of the same win.
#   nostage --prefill-staging false
#           the lend itself. A long prompt borrows the expert cache (exec.rs:4860) and WHILE LENT a
#           stage keeps ONE mixed graph (LENT_MIXED_KEPT=1, exec.rs:491), so every step whose shape
#           differs from the last is built, allocated and re-captured - a host cost with no token
#           term, which is exactly what the 1480 ms looks like. Without staging the prompt reads
#           host experts in place and 3 graphs stay kept: if the intercept drops, the constant IS
#           the lend, and the fix is graph reuse under lend rather than fewer, bigger steps.
#   vk16    --verify-kept-graphs 16
#   micro4k  --long-pipeline-micro 4096
#           the single-variable version of big16k, and the discriminator between the two readings
#           of the fit: if the wall is per ROUND (a 9216-token step is ten 1024-token rounds, and
#           §66.13's bytes land at 74-80 GB per round = one whole corpus), quadrupling the round
#           takes a third of the steps' floor out for free; if it is per STEP, micro4k moves
#           almost nothing and only the bigger max-batch does. big16k changes both at once, so
#           without this arm the two cannot be told apart. VRAM: 4096-token rounds are the shape
#           the #1216 cap was written for, and long_micro_cap is what makes or breaks it.
#           the other half of the same churn (#858: verify and prompt shapes share a stage's 3 kept
#           graphs, so a round walks through shapes and re-captures them next round).
# --stage-graph-stats goes on every arm: it only logs (runs/captures/lost, host ms), and it is how
# we tell graph churn from the engine's own work.
#
# The order matters: hostprof first, because it is the control for the four below and the only
# arm that says WHICH part of a step the constant is. Its C.queue/drain/A must land on
# production numbers, which also prices the instrumentation itself.
# Read per arm: drain vs 549-586 s, A (95.8 s), the fit's slope from the arm's own step lines,
# captures per 10 s vs runs, rider band, and C's prefix surviving. VRAM watch: b32k's step buffers
# are the 500-incident shape, so a boot that dies on the compute buffer is an answer, not a retry.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F8_PORT:-8097}
BIN=${F8_BIN:-/data/work/legion/bin-instr.new}
SUM=$OUT/summary-f8.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export LB_MODEL=qwen3.8-flash-next-test
export AGG_URL="http://127.0.0.1:$PORT"; export AGG_MODEL=qwen3.8-flash-next-test
export RT_TURNS=${RT_TURNS:-800000}; export RT_STORM=${RT_STORM:-3}
# Every prompt-bearing step logged, not just the >1-group ones (=2 reads counters after the step
# and gates nothing). The point: A's solo cold prefill ran at 1856 tok/s, which is the fit's
# MARGINAL rate (1/0.567 ms = 1765), so the 1480 ms intercept cannot belong to the prompt - it
# belongs to the steps that also carry a decoding row. =2 is what separates those two populations.
export LEGION_DEBUG_STEP_TIMING=${LEGION_DEBUG_STEP_TIMING:-2}
englog() { ls -t logs/legion-4-*.log 2>/dev/null | head -1; }
STATS="--stage-graph-stats"
armflags() { case $1 in
    hostprof) echo "$STATS" ;;
    big16k)  echo "--max-batch-tokens 16384 --long-pipeline-micro 8192 $STATS" ;;
    grid16k) echo "--prompt-step-grid 8192 --max-batch-tokens 16384 --long-pipeline-micro 8192 $STATS" ;;
    nostage) echo "--prefill-staging false $STATS" ;;
    vk16) echo "--verify-kept-graphs 16 $STATS" ;;
    micro4k) echo "--long-pipeline-micro 4096 $STATS" ;;
    *) return 1 ;; esac; }
say "f8 start port=$PORT bin=$BIN sha=$(cat ${BIN}.sha 2>/dev/null | cut -c1-8)"
for arm in ${F8_ARMS:-hostprof micro4k big16k nostage vk16}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  # Where the intercept lives, for free: the engine already bills a step by host phase
  # (engine/lm/host_time.rs, 5 s windows, microseconds per step) and by the laps before its
  # first stage launch (model/core/exec/step_front.rs, per step). Both are DEBUG and
  # target-scoped, so RUST_LOG reads them without changing what the engine decides.
  if [ "$arm" = hostprof ]; then
    export RUST_LOG="info,legion::engine::lm::host_time=debug,legion::model::core::exec::step_front=debug"
  else
    unset RUST_LOG
  fi
  say "== $arm flags=[$flags]"
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(englog)
  say "  up log=$lg"
  grep -m1 -iE "out of memory|illegal memory|compute buffer" "$lg" | cut -c1-200 | sed 's/^/   WARN /'
  timeout 2400 python3.11 eval/stormturn.py > "$OUT/$arm.p1" 2>&1
  say "  stormturn rc=$?"; sed 's/^/   /' "$OUT/$arm.p1" | tee -a "$SUM"
  timeout 1200 python3.11 eval/aggarm.py "f8-$arm" ${F8_AGG_WIN:-65536} ${F8_AGG_DOK:-300} > "$OUT/$arm.agg" 2>&1
  say "  aggarm rc=$?"; grep -E "^f8-$arm C" "$OUT/$arm.agg" | sed 's/^/   /' | tee -a "$SUM"
  cp "$lg" "$OUT/$arm.log"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  grep -E "stage graphs|captures" "$OUT/$arm.log" | tail -6 | cut -c1-260 | sed 's/^/   /' | tee -a "$SUM"
  if [ "$arm" = hostprof ]; then
    python3.11 tools/ac922/stepphase.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  fi
  grep "decode window formation" "$OUT/$arm.log" | tail -4 | sed 's/^/   /' | tee -a "$SUM"
  sleep 8
done
if [ "${F8_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore-f8" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore-f8" 2>/dev/null || tail -3 "$OUT/restore-f8")"
fi
say "f8 done"
