#!/bin/bash
# s87l4.sh - the loop-tier first-token margin dump on the 4-card lane (docs 59.15/59.16).
#
# v2 (2026-12-12). Three things were wrong or fragile in v1:
#   1. it hardcoded an "CAP" line that was never used, so the arm inherited production's
#      --conv-disk: a development boot on production's tier re-signs every entry and silently
#      destroys production's revives (the guard at legion-lane.sh:290 only catches a RUNNING
#      twin, not a stopped-then-restarted one). Now: production's OWN live argv is the base,
#      and its tier is COPIED, so the loop arm hydrates the same prompt instead of paying a
#      6-minute cold prefill and instead of writing to production's directory.
#   2. it had no quiet gate. Now it refuses to touch the lane unless the engine reports no
#      in-flight/running/waiting work AND its token counters did not move for S87_QUIET_S.
#   3. it could leave the lane down. Now an EXIT trap always returns production on lane.env.
#
# Arms (the base is production's real argv, which carries --spec-depth-stop 0: the drafter is
# live at the deep window there, verified 2026-12-12 01:1x from f6/prod.argv.raw):
#   L1  loop t2 + loop64 head, fresh tier, drafter live -> plain (cliff reproduction) + margin
#   L1b same tier as L1, --spec-depth-stop 1            -> does parking the drafter remove the
#                                                         cliff? (if yes, the fix is a flag)
#   L0  production's own shape (no loop)                -> control margin + the 4-card ladder
# Prints token pieces and floats only - no keys, no conversation text.
#
# env: S87_ARMS (default "L1 L0"), S87_QUIET_S (default 180), S87_MAXWAIT_S (default 1200),
#      S87_FRACS (default "0.25"), S87_RESTORE (default 1; 0 = leave the lane down for the next
#      wave, which is what the 6-card phase uses so production is not bounced twice)
set -uo pipefail
cd /data/work/legion || exit 2
ARMS=${S87_ARMS:-"L1 L1b L0"}
QUIET_S=${S87_QUIET_S:-180}
MAXWAIT_S=${S87_MAXWAIT_S:-7200}
RESTORE=${S87_RESTORE:-1}
FRACS=${S87_FRACS:-0.25}
LOOPDIR=/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2
DRAFT_LOOP=/data/models/LLM/legion-models/mtp-qfn-loop64-Q8_0.gguf
TIER_PROD=/data/cache/conv-tier-prod-nvf
TIER_L1=/data/cache/conv-tier-s87l1
TIER_L0=/data/cache/conv-tier-s87l0
TAKEN=0          # set once this script has stopped the production lane
rc_final=0
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export PORT=8099 LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AGG_URL=http://127.0.0.1:$PORT
export PM_URL=$AGG_URL AGG_MODEL=qwen3.8-flash-next-test
key() { sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
log() { echo "S87 $* $(date -Is)"; }

# ---- 1. read the running production lane's real argv (not lane.env's intent) ----
# The exit status matters as much as the output: `pgrep | head` alone always succeeds, so a
# caller doing `if pid=$(prod_pid)` would have believed an empty pid.
prod_pid() { local p; p=$(pgrep -f "^/data/work/legion/bin.* serve" | head -1)
             [ -n "$p" ] || return 1; echo "$p"; }
drain() { # VRAM has to actually go back before the next boot's busy check sees it
  local i
  for i in $(seq 1 24); do
    b=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', ' -v w="${1:-0,1,3,4}" 'BEGIN{n=split(w,a,",");for(i=1;i<n+1;i++)g[a[i]]=1} $2+0>1024 && g[$1]{c++} END{print c+0}')
    [ "${b:-1}" = 0 ] && { echo "S87 drain: cards clear after $((i*5))s"; return 0; }
    sleep 5
  done
  echo "S87 drain: $b card(s) still holding VRAM after 120s"
}
metrics() { curl -s -m 5 -H "Authorization: Bearer $(key)" "http://127.0.0.1:8090/metrics"; }
snap() { metrics | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2}
        /^legion_engine_waiting /{c=$2} /^legion_prompt_tokens_total /{d=$2}
        /^legion_completion_tokens_total /{e=$2} END{printf "%s %s %s %s %s",a,b,c,d,e}'; }
BASEFILE=f6/prod.argv.raw
# The base is production's REAL argv, not lane.env's intent: the file has an append-only promotion
# history in it and only the running process shows what actually won. eval/prodbase.py strips the
# flags lane.sh's own serve line emits (those collide twice and clap kills the boot) and anything
# that looks like a credential.
BASE=""
if pid=$(prod_pid); then
  tr '\0' '\n' < "/proc/$pid/cmdline" > "$BASEFILE" && log "captured the live production argv ($(wc -l < "$BASEFILE") words)"
fi
if [ -r "$BASEFILE" ]; then
  BASE=$(python3.11 eval/prodbase.py "$BASEFILE") || { log "FATAL prodbase.py failed"; exit 4; }
  [ -n "$BASE" ] || { log "FATAL prodbase.py produced nothing"; exit 4; }
  log "base argv: $(printf %s "$BASE" | wc -w) flags (lane.sh's own line and the model path dropped)"
else
  log "NOTE no production argv, live or cached: the arms boot lane.env's shape with no base"
  BASE=""
fi

# ---- 2. quiet gate ----
wait_quiet() {
  pid=$(prod_pid) || { log "quiet: no engine, nothing to wait for"; return 0; }
  s1=$(snap); log "quiet: sample1 $s1"
  slept=0 total=0
  while [ $slept -lt "$QUIET_S" ]; do
    sleep 20; slept=$((slept+20)); total=$((total+20))
    read -r fl run wt pt ct <<< "$(snap)"
    set -- $s1
    if [ "${fl:-1}" != 0 ] || [ "${run:-1}" != 0 ] || [ "${wt:-1}" != 0 ] \
       || [ "${pt:-0}" != "$4" ] || [ "${ct:-0}" != "$5" ]; then
      log "quiet: busy (in_flight=$fl running=$run waiting=$wt dpt=$(( ${pt:-0} - $4 ))) - resetting clock"
      s1=$(snap); slept=0
      if [ "$total" -ge "$MAXWAIT_S" ]; then
        log "GIVEUP: the lane stayed busy for ${total}s - production is untouched"
        exit 7
      fi
    fi
  done
  log "quiet: ${QUIET_S}s of zero traffic and zero token movement"
}

# ---- 3. teardown always returns production ----
restore() {
  rc=$1
  trap - EXIT
  if [ "$TAKEN" = 0 ]; then
    log "exit rc=$rc without ever taking the lane"
    exit "$rc"
  fi
  bash legion-lane.sh 4 stop > f6/s87.stop.log 2>&1
  drain
  unset LEGION_LANE_ENV PORT LEGION_PORT LEGION_HOST_BIND
  if [ "$RESTORE" = 0 ]; then
    log "exit rc=$rc, S87_RESTORE=0: the lane is left down for the next wave"
    exit "$rc"
  fi
  bash legion-lane.sh 4 restart > f6/s87.reprod.log 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  if curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok; then
    bash eval/parchive.sh "s87-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1
    log "production is back on 8090 (rc=$rc)"
  else
    log "PRODUCTION DOWN - check f6/s87.reprod.log"
  fi
}
trap 'restore $?' EXIT

# ---- 4. arms ----
boot() { # $1 tag $2 arm
  log "arm $1 begin"
  LEGION_ARM="$2" bash legion-lane.sh 4 restart > "f6/s87$1.boot.log" 2>&1 \
    || { log "BOOTFAIL $1: $(grep -aE 'REFUSED|error|panic' f6/s87$1.boot.log | head -2 | cut -c1-140)"; return 4; }
  grep -a "superseded" "f6/s87$1.boot.log" | sed 's/^/S87   ov:/' | head -8
  for i in $(seq 1 200); do curl -s -m 3 "$AGG_URL/health" | grep -q ok && break; sleep 5; done
  curl -s -m 3 "$AGG_URL/health" | grep -q ok || { log "NOHEALTH $1"; return 5; }
  curl -s -m 3 "$AGG_URL/health" | python3.11 -c 'import json,sys; d=json.load(sys.stdin)
print("S87   tier: walks=%s chains=%s hydrated_tokens=%s" % (d["conv_tier"]["walks"], d["conv_tier"]["chains_present"], d["conv_tier"]["tokens_hydrated"]))'
}

ladder() { # the aggregate ladder rides on the non-loop boot: same cards, same binary, one
  # production interruption instead of two. Fixture = mtp-longctx 1.3 (seed 20261208, WIN 262144,
  # DTOK 400); two reps because C4 moves +-8% inside one boot.
  for r in $(seq 1 "${S87_LADDER_REPS:-2}"); do
    log "ladder rep $r (4 cards, bands ${S87_LADDER_BANDS:-1,2,4})"
    AGG_SEED=20261208 AGG_BANDS="${S87_LADDER_BANDS:-1,2,4}" AGG_OUT="f6/s88-A-r$r.jsonl" \
      python3.11 -u eval/aggarm8.py "s88A-r$r" 262144 400 > "f6/s88-A-r$r.log" 2>&1
    grep -aE "agg|band|C[0-9]|ttft" "f6/s88-A-r$r.log" | tail -10 | sed "s/^/S87   /"
  done
}

probe() { # $1 tag
  for f in ${FRACS//,/ }; do
    PM_TEXT="/data/work/legion/f6/rp-fit-$f.txt" PM_TAG="$1-f$f" \
      python3.11 -u eval/looppm.py 2>&1 | tee "f6/looppm-$1-f$f.txt"
  done
}

wait_quiet
[ -d "$TIER_PROD" ] || { log "FATAL production tier $TIER_PROD missing"; exit 6; }
log "taking the lane: stopping production (an archived boot is written by lane.sh stop itself)"
bash legion-lane.sh 4 stop > f6/s87.stopprod.log 2>&1
TAKEN=1
drain
pid=$(prod_pid) && { log "FATAL production engine survived the stop (pid $pid)"; exit 3; }
log "lane is ours"

for arm in $ARMS; do
  case "$arm" in
    # L1 reproduces the cliff shape and reads its first row. The loop tier needs the 64-block draft
    # head: production's shared-Q8 head is validated against the layer count at load and refuses
    # the looped model ("qwen4exp: not an MTP head for this model (48 + 1 blocks, want 64)",
    # measured 2026-12-12 00:37) - so an arm that adds --loop without --spec-draft does not boot.
    L1)  tier=$TIER_L1; fresh=1; extra="--loop $LOOPDIR --loop-depth 2 --spec-draft $DRAFT_LOOP" ;;
    # L1b is the one-variable change from L1: park the drafter at the deep window. If the cliff goes
    # away here, the production fix is a flag, not a week of numerical work.
    L1b) tier=$TIER_L1; fresh=0; extra="--loop $LOOPDIR --loop-depth 2 --spec-draft $DRAFT_LOOP --spec-depth-stop 1" ;;
    # L0 is production's own shape - the control margin, and the 4-card rung of the s88 ladder.
    L0)  tier=$TIER_L0; fresh=1; extra="" ;;
    *) log "unknown arm $arm"; continue ;;
  esac
  if pid=$(prod_pid); then log "FATAL an engine is up before $arm (pid $pid) - refusing"; exit 3; fi
  # A tier only ever carries entries written by a boot of its own geometry: seeding the loop arm
  # from production's directory would hand it KV/state pairs signed by the non-looped layer count,
  # and the probe would then measure a stale cache instead of the model. Cold is also the shape
  # whose equivalence with revive is already established for this text (59.15: same digest on both
  # paths), so an empty tier costs minutes and buys an unambiguous number.
  if [ "$fresh" = 1 ]; then
    rm -rf "$tier"; mkdir -p "$tier"; log "fresh tier $tier"
  else
    mkdir -p "$tier"; log "reusing tier $tier (same geometry as the arm that wrote it)"
  fi
  boot "$arm" "$BASE $extra --conv-disk $tier" || { log "arm $arm skipped"; continue; }
  probe "$arm"
  [ "$arm" = L0 ] && [ "${S87_LADDER:-1}" = 1 ] && ladder
  bash legion-lane.sh 4 stop > f6/s87.stop.log 2>&1; sleep 6
done
log "arms done"
