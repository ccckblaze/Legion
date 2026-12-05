#!/bin/bash
# r5t - the admission floor, on the instrument that just went in (S66 ⑤).
#
# S66 measured a 6-8 s `queue_ms` on every warm deep turn of a 5.8 h production boot with the lane
# otherwise idle, and proved the log cannot say who held the row. The binary now says: one
# `admission waited` line per request over a second, split into `pop_ms` (the queue's own hold:
# parking, hydration waves, the window budget, room in the batch) and `place_ms` (the pool's KV
# blocks or the cold-tier gate), with `first_pop_ms` showing how long before the pop first tried.
#
# Two arms, one conversation replayed the way an agent chain replays it (eval/turnqueue.py:
# cold deep prompt, then the reply, then the same conversation back-to-back, then after a pause):
#   t_prod  the production argv, inherited whole from lane.env (gate 5000 and all of it)
#   t_gate0 as t_prod with `--conv-disk-hydrate-gate-ms 0`, the §57 pre-gate behavior
# If the floor is the gate, T2 pays it and T3 (after the pause) does not, and t_gate0 has no
# `place_ms` at all. If the floor is KV blocks or the pop, both arms pay it identically and the
# answer is a capacity ticket, not a writer-race one.
#
# Which fixture drives an arm is armdriver(): `u_storm` asks the other half of S66 - not "is the
# pool full" (r5t answered that, and it is not) but "does a warm turn wait out someone else's cold
# prefill step", which is what a 130 K-token step costs a lane that only admits at step boundaries.
#
# Each arm parks `RT_PARK` distinct deep conversations first (eval/parkdeep.py). That was written
# for the capacity hypothesis; S66.2 refuted it (99.7 % parked and a cold deep prompt still admitted
# in 1 ms), so the step-shape arms run with RT_PARK=0 and get their 17 minutes back. Keep a nonzero
# RT_PARK only when the question is about the pool.
#
# The m2048 arms collect the ticket prefill-shaping 43.5 left open: it vetoed `micro 4096` because
# the mixed band is compute-bound past 2048, while the same section says 2048 wins in both bands -
# and the launcher is still pinned at 1024 (`legion-lane.sh:36`, whose `micro_for` clamp collapses
# to [1024,1024] at that value). Halving bytes/token should halve a step, and S66.3 says the
# warm-turn floor IS a step, so one arm reads prefill wall and `queue_ms` at the same time.
#
# Which arms run is `RT_ARMS`, so the same parked-pool harness can price a candidate without a new
# script. `u_od1` is the config-only face of the reservation problem: `reserve` charges every request
# prompt + max_tokens, which at `--default-max-tokens 32768` is 512 blocks of pure speculation about
# generation length, and `on-demand` charges prompt + a step - but it is refused while decoding
# groups are in flight (`preempt::resolve`), so it has to come with `--pipeline-groups 1`. That trade
# (no phantom reservation against one group per step) is what the arm measures.
#
# Dev lane: cards 2,5, port 8099, bind 127.0.0.1. Production on 0,1,3,4 stays up and is recorded.
set -uo pipefail

cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=/data/work/legion/bin-admitbill
PROFILE=/data/work/profiles/r5pair.bin
TIER=/data/cache/conv-tier-r5t
UD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
OUT=/data/work/legion/r5t
PORT=8099
mkdir -p "$OUT"
SUM=$OUT/summary.txt
: > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
xid() { dmesg 2>/dev/null | grep -c Xid; }
XID0=$(xid)

export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LB_API_KEY:-${LEGION_API_KEY:-}}"')
unset LEGION_EXTRA LEGION_ARM
if env | grep -q '^LEGION_'; then say "FATAL LEGION_* still in the harness env"; exit 2; fi
export LB_URL="http://127.0.0.1:$PORT"
export LB_MODEL=qwen3.8-flash-next-test
# S66's floor is a deep-turn effect: production pays it at 183 K-token turns, where a warm request
# needs its new prompt tokens plus `--default-max-tokens` of headroom against a pool that is already
# 97.7 % parked. An 18 K-token turn has 400 blocks of margin and cannot show it, so the fixture runs
# at the production depth (600 K chars / 3.262 chars-per-token ~ 184 K tokens).
export RT_TURNS=${RT_TURNS:-600000}
# Production's floor was read with the pool 97.7 % parked by finished conversations; an idle lane is
# 99 % free, so nothing has to reclaim and the floor does not exist to be measured. Park first - the
# same number of distinct deep conversations in both arms, so the arms stay paired.
export RT_PARK=${RT_PARK:-6}
export RT_PARK_TOKENS=${RT_PARK_TOKENS:-$RT_TURNS}

kvgauge() {  # what the pool looked like, so a null result can be told from a fixture too shallow
  curl -s -m 5 -H "x-api-key: $LB_API_KEY" "http://127.0.0.1:$PORT/metrics" 2>/dev/null |
    awk '/^legion_engine_kv_blocks_used/{u=$2} /^legion_engine_kv_blocks_total/{t=$2}
         END{if(t)printf "kv_blocks %d/%d (%.1f %%)", u, t, 100.0*u/t; else printf "kv_blocks n/a"}'
}

prodload() {
  local lg cut
  lg=$(ls -t /data/work/legion/logs/legion-4-*.log 2>/dev/null | head -1)
  [ -n "$lg" ] || { echo "prod:none"; return; }
  cut=$(date -u -d '-5 minutes' +%Y-%m-%dT%H:%M:%S)
  echo "prod_req_5min=$(awk -v c="$cut" '/request done/ && substr($0,1,19) >= c {n++} END {print n+0}' "$lg" 2>/dev/null)"
}

mkarm() {  # mkarm <name> <extra argv>
  local arm=$1 flagx=$2
  cp lane.env "lane.env.r5t_$arm"
  {
    echo "# r5t_$arm $(date -Is) dev-2card cards 2,5 admission-floor instrument"
    echo "export LEGION_MODEL=$UD"
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_DEBUG_STEP_TIMING=0"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE $flagx\""
  } >> "lane.env.r5t_$arm"
}

alive() { curl -s -m 5 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; }
errcount() { grep -icE "invalid argument|cuMemCreate|out of memory|cudaError|error 700|panicked" "$1" 2>/dev/null || true; }

runarm() {  # runarm <name> <extra argv>, fixture from armdriver
  local arm=$1 flagx=$2 log p rc n drv
  drv=$(armdriver "$arm")
  mkarm "$arm" "$flagx"
  say "== $arm begin $(prodload) xid=$XID0"
  LEGION_LANE_ENV="/data/work/legion/lane.env.r5t_$arm" "$LANE" 2 start > "$OUT/$arm.boot" 2>&1 || {
    say "BOOT-FAIL"; tail -12 "$OUT/$arm.boot" | sed 's/^/    /' | tee -a "$SUM"; return 1; }
  log=$(ls -t logs/legion-2-*.log | head -1)
  say "  park phase start $(kvgauge)"
  timeout 5400 python3.11 eval/parkdeep.py > "$OUT/$arm.park" 2>&1
  say "  park rc=$? -> $(tail -1 "$OUT/$arm.park" 2>/dev/null)"
  sed 's/^/    /' "$OUT/$arm.park" | tee -a "$SUM"
  for p in 1 2; do
    say "  pass$p pre-state $(kvgauge) $(prodload)"
    timeout 2400 python3.11 "$drv" > "$OUT/$arm.p$p" 2>&1
    rc=$?
    say "  replay pass$p rc=$rc"
    sed 's/^/    /' "$OUT/$arm.p$p" | tee -a "$SUM"
    alive || { say "  PASS$p-DEAD"; break; }
    say "  pass$p post-state $(kvgauge)"
    sleep 10
  done
  n=$(grep -c "admission waited" "$log" 2>/dev/null || true); n=${n:-0}
  say "  instrument lines=$n  (last three below)"
  grep "admission waited" "$log" 2>/dev/null | tail -3 | cut -c1-260 | sed 's/^/    /' | tee -a "$SUM"
  say "  end-state alive=$(alive && echo yes || echo NO) xid=$(xid) err_lines=$(errcount "$log")"
  cp "$log" "$OUT/$arm.log"
  "$LANE" 2 stop > /dev/null 2>&1
  say "== $arm end"
}

armdriver() {
  case $1 in
    u_storm | u_storm_pi4k | u_storm_m2048) echo "eval/stormturn.py" ;;
    u_wave  | u_wave_pi4k  | u_wave_m2048)  echo "eval/waveturn.py" ;;
    *)       echo "eval/turnqueue.py" ;;
  esac
}

armflags() {
  case $1 in
    t_prod)  echo "" ;;
    t_gate0) echo "--conv-disk-hydrate-gate-ms 0" ;;
    u_od1)   echo "--pipeline-groups 1 --kv-admission on-demand" ;;
    # The bare storm and wave shapes are controls: same fixture, production's own argv. armdriver
    # already routed them; without a case here the chain died on "FATAL unknown arm" at 15:11.
    u_storm | u_wave) echo "" ;;
    u_storm_pi4k) echo "--prefix-cache-interval 4096 --prefix-cache-states 48" ;;
    u_storm_m2048) echo "--long-pipeline-micro 2048" ;;
    u_wave_m2048)  echo "--long-pipeline-micro 2048" ;;
    u_wave_pi4k)  echo "--prefix-cache-interval 4096" ;;
    u_od1g0) echo "--pipeline-groups 1 --kv-admission on-demand --conv-disk-hydrate-gate-ms 0" ;;
    *) return 1 ;;
  esac
}

say "r5t start port=$PORT xid0=$XID0 bin=$(cat /data/work/legion/bin-admitbill.sha 2>/dev/null)"
for arm in ${RT_ARMS:-t_prod t_gate0}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  say "-- arm $arm flags=[$flags] fixture=$(armdriver "$arm")"
  runarm "$arm" "$flags" || say "-- $arm did not complete"
  sleep 15
done
say "r5t done xid_final=$(xid) (start $XID0)"
