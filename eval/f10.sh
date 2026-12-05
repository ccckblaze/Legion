#!/bin/bash
# f10 - the wall-share wave (S68), on a binary carrying the `wall-share` patch.
#
# f8 re-priced the counted knob (`LEGION_DECODE_INTERLEAVE=N`): after every prompt-bearing step it
# runs exactly N whole decode-only steps, which serves the rows in the window, and S63.3 judged it
# on a 2-card fixture where prefilling and decoding were almost never non-empty together, so the
# knob never fired. At the production shape a rider advances once per ~7 s step (0.14 tg), and N
# rounds of ~30 ms each is +N x 0.43 % of the step's wall: the counted form should be worth x16 at
# N=16. Its defect is that the price is shape-dependent, which is why the same switch read as -19 %
# on another fixture: 16 rounds of 30 ms on a 1.2 s warm step is +40 %.
#
# `LEGION_DECODE_WALL_SHARE=<pct>` is the same trade priced per step: after a prompt-bearing step,
# buy rounds until pct % of that step's own wall is spent, timing each one. A budget is invariant
# to step size, so one number carries from the warm lane to the storm.
#
# The arms:
#   ws0     the patched binary, neither env set. It must reproduce f8's il0/production to noise,
#           which is the patch's inertness check as much as a control (det3 runs after the boot).
#   ws20    the conservative production candidate: a storm step gives ~1.4 s to the rows.
#   ws40    where the doctrine (decode first, prefill may yield) says the trade is worth taking.
#   ws40g1  ws40 with --pipeline-groups 1: g1 made the engine take more, smaller decode-shaped
#           steps (S67: mean 2.12 streams at once), and a round is cheaper there, so the same
#           budget buys more tokens. g1 alone lost 30 % of the warm aggregate; the question is
#           whether the storm gains more than the warm lane loses.
#
# Read per arm, in this order: the tg column of `deepprobe` where others > 0 (the deliverable),
# then A and drain from stormturn (what prefill paid), then the warm C1/C2/C4 (what the lane pays
# when nothing is being read), then gradbill's two shares. Any arm that wins goes to the gates
# (det3+quant_quality+divprobe+NIAH+acc-drift) before it is quoted as production, per S68.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F10_PORT:-8097}
BIN=${F10_BIN:-/data/work/legion/bin-ws.new}
SUM=$OUT/summary-f10.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export LB_MODEL=qwen3.8-flash-next-test
export AGG_URL="http://127.0.0.1:$PORT"; export AGG_MODEL=qwen3.8-flash-next-test
export RT_TURNS=${RT_TURNS:-800000}; export RT_STORM=${RT_STORM:-3}
export LEGION_DEBUG_STEP_TIMING=${LEGION_DEBUG_STEP_TIMING:-2}
englog() { ls -t logs/legion-4-*.log 2>/dev/null | head -1; }
armenv() { case $1 in
    ws0) echo "" ;; ws5) echo 5 ;; ws20) echo 20 ;; ws45) echo 45 ;; ws70) echo 70 ;; ws90) echo 90 ;; *) return 1 ;; esac; }
armflags() { case $1 in
    ws0|ws5|ws20|ws45|ws70|ws90) echo "--stage-graph-stats" ;;
    *) return 1 ;; esac; }
say "f10 start port=$PORT bin=$BIN sha=$(cat ${BIN}.sha 2>/dev/null | cut -c1-8)"
# S69.3 recalibrates the dial from hostprof instead of from the old estimate. The patch spends
# budget = step_ms x share/(100-share) after every prompt-bearing step, and a decode-only round at
# this shape is 28-34 ms (hostprof: tokens=0 n=28 ms/step=28; the warm rows run 34 tg). With the
# storm step at 6.5 s that prices the arms as rounds bought per step, and a rider's tg is
# (1+rounds)/(6.5+budget):
#   ws0   ~0.15 (the present shape: one advance per prompt step, which is what §69.1 measured)
#   ws5   ~11 rounds,   0.34 s  -> tg ~1.7,  PP wall +5 %
#   ws20  ~54 rounds,   1.63 s  -> tg ~6.8,  PP wall +25 %
#   ws45  ~135 rounds,  5.32 s  -> tg ~17,   PP wall +82 %
# So the acceptance line (others>=2 median >= 15) sits at share ~45, and this wave reads whether the
# straight line holds there or the rounds stop being free. ws45 is the arm that decides whether the
# mechanism reaches the deliverable or only softens it; it is not a guess that 20 % was the switch.
# Non-bitwise (fewer shared step sums per round), so a winner goes through the gates before adoption.
for arm in ${F10_ARMS:-ws0 ws5 ws20 ws45}; do
  pct=$(armenv "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  flags=$(armflags "$arm") || { say "FATAL flags $arm"; exit 2; }
  if [ -n "$pct" ]; then export LEGION_DECODE_WALL_SHARE=$pct; else unset LEGION_DECODE_WALL_SHARE; fi
  unset LEGION_DECODE_INTERLEAVE
  # The patch logs its own rounds at DEBUG (lm.rs "decode wall rounds": step_ms/budget_ms/rows).
  # Reading it beats inferring rounds from tg, and the DEBUG line is target-scoped: it changes what
  # the engine prints, never what it decides (same argument as f8's hostprof arm).
  # S69.7: the trigger set of the wall rounds is `prefilling && !decoding.is_empty()`, and buying
  # rounds shrinks it (il0 billed 65 such steps, il16 only 7-8). Separating "the unit price r is
  # wrong" from "the trigger set collapsed" needs the round bill on EVERY arm that buys rounds,
  # not on one of them, so the DEBUG target is on for ws5/ws20/ws45. ws0 stays as il0 ran it
  # (no RUST_LOG) so it remains a clean inertness control.
  case " ${F10_RLOG_ARMS:-ws5 ws20 ws45 ws70 ws90} " in
    *" $arm "*) export RUST_LOG="info,legion::engine::lm=debug" ;;
    *) unset RUST_LOG ;;
  esac
  say "== $arm share=${pct:-off} flags=[$flags]"
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(englog); say "  up log=$lg"
  grep -m1 -iE "out of memory|illegal memory|compute buffer|unsupported" "$lg" | cut -c1-200 | sed 's/^/   WARN /'
  timeout 2400 python3.11 eval/stormturn.py > "$OUT/$arm.p1" 2>&1
  say "  stormturn rc=$?"; sed 's/^/   /' "$OUT/$arm.p1" | tee -a "$SUM"
  timeout 1200 python3.11 eval/aggarm.py "f10-$arm" ${F10_AGG_WIN:-65536} ${F10_AGG_DOK:-300} > "$OUT/$arm.agg" 2>&1
  say "  aggarm rc=$?"; grep -E "^f10-$arm C" "$OUT/$arm.agg" | sed 's/^/   /' | tee -a "$SUM"
  cp "$lg" "$OUT/$arm.log"
  python3.11 eval/deepprobe.py "$OUT/$arm.log" 100000 2>&1 | sed -n 1,16p | sed 's/^/   /' | tee -a "$SUM"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  # Direct bill of the dial: rounds actually bought per prompt-bearing step.
  grep "decode wall rounds" "$OUT/$arm.log" 2>/dev/null | tail -400 | \
    python3.11 -c 'import sys,re
    xs=[]
    for l in sys.stdin:
        m=re.search(r"budget_ms=(\d+) rounds=(\d+) rows=(\d+)", l)
        if m: xs.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    if not xs: print("   wall rounds: (no lines - arm ran without RUST_LOG)"); raise SystemExit
    rs=[r for _,r,_ in xs]; bs=[b for b,_,_ in xs]
    rs.sort(); bs.sort()
    print("   wall rounds n=%d med=%d p90=%d budget_med=%d ms rows_med=%d" % (
        len(rs), rs[len(rs)//2], rs[int(len(rs)*0.9)], bs[len(bs)//2],
        sorted(x[2] for x in xs)[len(xs)//2]))' 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  python3.11 tools/ac922/gradbill.py "$OUT/$arm.log" 2>&1 | tail -14 | sed 's/^/   /' | tee -a "$SUM"
  # The patch's own bill: rounds bought per step, at the step's real cost.
  grep "decode wall rounds" "$OUT/$arm.log" | tail -4 | cut -c1-200 | sed 's/^/   /' | tee -a "$SUM"
  n=$(grep -c "decode wall rounds" "$OUT/$arm.log")
  say "  wall-round lines=$n $([ "$n" = 0 ] && [ "$arm" != ws0 ] && echo "<- THE KNOB NEVER FIRED, read the arm as void")"
  grep "decode window formation" "$OUT/$arm.log" | tail -3 | cut -c1-240 | sed 's/^/   /' | tee -a "$SUM"
  # The whole boot's veto bill, summed (S69.7): `subgroup` is the only shape term a config change
  # can move, and `prefilling` is the number of steps the wall rounds are able to fire on.
  grep "decode window formation" "$OUT/$arm.log" | \
    sed 's/.*veto_prefilling=\([0-9]*\) veto_lend=\([0-9]*\) veto_cache=\([0-9]*\) veto_geometry=\([0-9]*\) veto_shape=\([0-9]*\) formed=\([0-9]*\).*single_seq_steps=\([0-9]*\) subgroup_steps=\([0-9]*\) max_decoding=\([0-9]*\)/\1 \2 \3 \4 \5 \6 \7 \8 \9/' | \
    awk '{p+=$1;l+=$2;c+=$3;g+=$4;s+=$5;f+=$6;si+=$7;sg+=$8;if($9>md)md=$9;n++} END{printf "   formation BOOT n=%ds prefilling=%d lend=%d cache=%d geom=%d shape=%d formed=%d single=%d subgroup=%d maxdec=%d\n", n,p,l,c,g,s,f,si,sg,md}' | tee -a "$SUM"
  sleep 8
done
if [ "${F10_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore-f10" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore-f10" 2>/dev/null || tail -3 "$OUT/restore-f10")"
fi
say "f10 done"
