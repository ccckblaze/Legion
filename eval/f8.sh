#!/bin/bash
# f8 - what the per-step floor is made of, and the two knobs S26 prices as the aggregate's switch.
#
# S66.13 fitted 345 prompt-bearing steps as step_ms = 1480 + 0.567 x token, and read the constant
# as the price of carrying something besides the prompt. S67 refit 496 steps with that variable
# held: at equal size a step with riding rows costs 134 ms more than one without, so the ~1.5 s
# floor belongs to EVERY prompt-bearing step, and its bytes are flat at 77-91 MB/token. The floor
# is not moved by any step-SIZE knob (f5/f6 proved shrinking multiplies it); these arms ask what
# it is, and one arm asks a bigger question.
#
# The bigger question is S26.2's arithmetic, which nobody has tested: a riding row's round reads
# 42 GB while the expert cache is lent to a long prompt and 5 GB while it is not, so tg = BW /
# round-bytes is 103/42 = 2.4 or 103/5 = 20+. The boot bills the lend per card - "long prompts
# keep the hottest cached experts kept_mib=4061" against expert_cache_mib=7359 - so ~3.3 GiB of
# resident experts is what the staging ring takes, and the layers that lend everything feed the
# riding rows from host memory. That is the whole "one stream at 30, the rest at 0.6-2" shape, and
# `--prefill-staging false` closes it by lending nothing. The #1216 note that prompts get ~10x
# slower without staging was about compute buffers spilling to host memory, not about reading
# experts in place over the link, which is what the steps already do at 74-80 GB/s.
#
# S68 RETARGETS THE ORDER. Two readings of the same logs moved the first arm:
#
#   - `decode window formation` bills, summed over every 4-card arm log we have (f5's t/m/a
#     families, f7's g1/g1i, the 15:17 production boot): `veto_lend` and `veto_cache` are
#     **zero everywhere**. The gates that do fire are `veto_prefilling` (a prompt is being read,
#     and engine/lm/pipe.rs says in words that groups form only while nothing else runs) and
#     `veto_shape` (`groups_of(decoding.len(), 4, 1) < 2` -- at that moment only one sequence
#     has finished its prompt). So `nostage` cannot graduate riders during a storm: it unlocks a
#     gate that was never shut. It stays in the list last, as a byte-bill probe of the riding
#     round, not as the wave's hope.
#   - `gradbill.py` on the production boot: cold arrivals and the prompt bill consume the wall,
#     and a riding row advances once per prompt-bearing step (0.087-1.1 tg). The wall is the
#     resource, and the doctrine for this lane is decode-first with prefill allowed to yield.
#     `LEGION_DECODE_INTERLEAVE` is exactly a wall-share dial: `extra` whole decode-only steps
#     after every prompt-bearing one, `self.step(&mut decoding, &mut Vec::new())` -- which serves
#     the riding rows, not only the fast lane. Predicted tg of a rider: (1+IL)/(S+IL*r) with
#     S ~7.0 s and r ~30 ms, i.e. IL=16 -> 2.3 (x16), IL=48 -> 5.0 (x35) for +7%/+21% of PP wall.
#     It was judged negative in S63.3 on a 2-card dev fixture where the arm's C2/C4 never moved;
#     that fixture had `decoding` empty for most of the storm, which is the one shape where the
#     knob cannot fire. Re-priced here at the production shape, and non-bitwise (fewer shared
#     step sums per round), so any winner goes through the three gates before it is adopted.
#
#   il0/il16/il48  LEGION_DECODE_INTERLEAVE unset/16/48, production argv otherwise
#           the curve, not the switch: il0 is the control in the same fixture family, and the
#           read is deepprobe's tg column at `others` > 0 plus the storm drain (PP's price).
#
# The arms, one variable each, in the order they are run:
#   nostage  --prefill-staging false
#           nothing lent: every cached expert stays put and the riding rows should graduate from
#           the 2.4 band, while a prompt round reads its experts in place over the same links.
#           The decode-first ticket of this wave - the prompt may pay, the aggregate is the point.
#           It also reads the lend's graph churn: while lent, a stage keeps ONE mixed graph
#           (LENT_MIXED_KEPT=1, exec.rs:491), so a step whose shape differs from the last is built
#           and re-captured - a host cost with no token term. If the floor drops here, it is the lend.
#   peer     --prefill-peer-stage
#           keeps the design and buys the same copies at ~135 GB/s over two links instead of ~70
#           over one, using the idle peer's SMs (help: the same outputs). Only helps where a stage
#           really runs a prompt alone, which the storm says is rare - so this is a cheap check,
#           not a hope.
#   hostprof production shape + --stage-graph-stats + the engine's own two DEBUG phase bills
#           (host time per step, step front us). It names the floor: a lap or phase, or Exec with
#           nothing else filled. It is also the control for the arms above: its C.queue/drain/A
#           must land on production's 273.4 / 549-586 / 95.8 s, which prices the instrumentation.
#   big16k   --max-batch-tokens 16384 --long-pipeline-micro 8192
#           the amortization probe: a deep step's rows are row 1 capped by the ring at 8192 and
#           row 2 by ride = micro (1024), so the step holds 9216 and pays 1480 + 0.567 x 9216.
#           Raise both to 8192 and the same floor spreads over 16384 tokens: 1522 tok/s, +16%.
#           VRAM is the risk (the compute buffer, the 500 shape); a boot that dies is an answer.
#   vk16     --verify-kept-graphs 16
#           the other half of the churn: verify and prompt shapes share a stage's 3 kept graphs
#           (#858), so a round walks through shapes and re-captures them next round.
#   micro4k  --long-pipeline-micro 4096
#           the single-variable version of big16k, and the discriminator between per-ROUND and
#           per-STEP: if the wall is a round (a 9216-token step is ten 1024-token rounds), a
#           4x-longer round takes a third of the floor out for free; if it is a step, micro4k
#           moves nothing and only the bigger max-batch does.
#
# --stage-graph-stats goes on every arm: it only logs (runs/captures/lost, host ms), and it is how
# we tell graph churn from the engine's own work.
# Read per arm: drain vs 549-586 s, A (95.8 s), the fit's slope from the arm's own step lines,
# captures per 10 s vs runs, the rider band (tg by others: >= 2 rows at >= 15 is the pass), and
# C's prefix surviving.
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
    peer) echo "--prefill-peer-stage $STATS" ;;
    micro4k) echo "--long-pipeline-micro 4096 $STATS" ;;
    il[0-9]*) echo "$STATS" ;;   # any IL=N, so the exchange rate can be probed at a new point
    *) return 1 ;; esac; }
say "f8 start port=$PORT bin=$BIN sha=$(cat ${BIN}.sha 2>/dev/null | cut -c1-8)"
for arm in ${F8_ARMS:-il0 il16 il48 big16k nostage}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  # S68: the interleave knob is an env var, so it is set here, not in $flags. il0 leaves it
  # unset, which is the same code path as production (decode_interleave() defaults to 0).
  case $arm in
    il*) export LEGION_DECODE_INTERLEAVE=${arm#il} ;;
    *) unset LEGION_DECODE_INTERLEAVE ;;
  esac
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
  # S68: the rider band beside the step bill. Production sits at 0.1-1.1 tg there;
  # the pass criterion of the il arms is that column moving at the same boot shape.
  say "  deepprobe (deep requests: tg by overlap)"
  python3.11 eval/deepprobe.py "$OUT/$arm.log" 100000 2>&1 | sed -n 1,14p | sed "s/^/   /" | tee -a "$SUM"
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
