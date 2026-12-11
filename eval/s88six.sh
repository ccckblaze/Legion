#!/bin/bash
# s88six.sh - 4 cards or 6: measure, do not extrapolate (docs 59.17).
#
# Why this exists: the 4->6 step was argued from structure ("each card carries fewer layers, so
# the second and third row of a window get cheaper") and never paired against the promoted shape
# on one binary. Since then three things moved: NVFP4 weights, the doubled DIMM channel count, and
# the S86 capacity line. The only claim that survives is a same-session A/B on the same fixture.
#
# Fixture: eval/aggarm8.py with AGG_SEED=20261208, WIN=262144, DTOK=400 - the exact shape of the
# mtp-longctx 1.3 anchors. Content per prompt index is seed-derived, so the 4-card and 6-card runs
# read the same six conversations; the cold prefill is paid once per geometry, and a second
# invocation lands on the conv tier, which is the repeat sample the C4 band needs (+-8% in-boot).
#
#   A: cards 4, lane.env,        tier conv-tier-s88four, bands 1,2,4
#   B: cards 6, lane.env.six,    tier conv-tier-s88six,  bands 1,2,4,6
# C6 is the structural upside: six concurrent full windows is outside a 4-card budget by definition.
#
# Gate: production must show zero in-flight, zero queued and no token movement for S88_QUIET_S
# before the lane is touched, and the whole chain refuses to run if it never goes quiet.
# Production returns on lane.env at the end, archived. Prints numbers only.
#
# env: S88_ARMS (default "A B"), S88_REPS (default 2), S88_QUIET_S (180), S88_RESTORE (1),
#      S88_BANDS_A (1,2,4), S88_BANDS_B (1,2,4,6), S88_WIN (262144)
set -uo pipefail
cd /data/work/legion || exit 2
ARMS=${S88_ARMS:-B}   # arm A (the 4-card ladder) rides inside s87l4.sh L0; B is the 6-card one
REPS=${S88_REPS:-2}
QUIET_S=${S88_QUIET_S:-180}
RESTORE=${S88_RESTORE:-1}
WIN=${S88_WIN:-262144}
TIER_FOUR=/data/cache/conv-tier-s88four
TIER_SIX=/data/cache/conv-tier-s88six
export LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AGG_URL=http://127.0.0.1:8099
export AGG_MODEL=qwen3.8-flash-next-test
key() { sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
log() { echo "S88 $* $(date -Is)"; }
eng_pid() { local p; p=$(pgrep -f "^/data/work/legion/bin.* serve" | head -1); [ -n "$p" ] || return 1; echo "$p"; }
drain() { local i b; for i in $(seq 1 30); do
    b=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', ' '$2+0>1024{c++} END{print c+0}')
    [ "${b:-1}" = 0 ] && { log "cards clear ($((i*5))s)"; return 0; }; sleep 5
  done; log "WARN $b card(s) still holding VRAM"; }
wait_quiet() {
  eng_pid >/dev/null || { log "quiet: no engine up"; return 0; }
  local k s1 s2 waited=0; k=$(key)
  while :; do
    eng_pid >/dev/null || { log "quiet: no engine on 8090, nothing to wait for"; return 0; }
    s1=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
         | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
    sleep "$QUIET_S"; waited=$((waited+QUIET_S))
    s2=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
         | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
    if [ -z "$s1" ] || [ "$s1" != "$s2" ] || [ "${s1%% *}" != 0 ]; then
      log "quiet: busy ($s1 -> $s2), $waited s"
      [ $waited -gt "${S88_MAXWAIT_S:-7200}" ] && { log "GIVEUP: busy for ${waited}s, production untouched"; exit 7; }
      continue
    fi
    log "quiet: open after ${waited}s"; return 0
  done
}
restore() {
  rc=$?; trap - EXIT
  unset LEGION_LANE_ENV
  bash legion-lane.sh 6 stop >/dev/null 2>&1; bash legion-lane.sh 4 stop >/dev/null 2>&1
  drain
  [ "$RESTORE" = 1 ] || { log "exit rc=$rc, restore skipped"; return; }
  bash legion-lane.sh 4 restart > f6/s88.reprod.log 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok \
    && { bash eval/parchive.sh "s88-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1; log "production back on 8090"; } \
    || log "PRODUCTION DOWN - f6/s88.reprod.log"
}
trap restore EXIT

ladder() { # $1 cards, $2 lane env, $3 tier, $4 tag, $5 bands
  # (2026-12-12 01:41: the first two were swapped here once - lane.sh got the lane FILE as its
  # card count and answered "cards must be 2, 4 or 6" inside a second of the arm's begin.)
  local cards=$1 lane=$2 tier=$3 tag=$4 bands=$5
  export LEGION_LANE_ENV=$lane
  mkdir -p "$tier"
  log "$tag begin: cards=$cards tier=$tier bands=$bands"
  bash legion-lane.sh "$cards" restart > "f6/s88$tag.boot.log" 2>&1 \
    || { log "BOOTFAIL $tag: $(grep -aE 'REFUSED|panic|error:' f6/s88$tag.boot.log | head -2 | cut -c1-150)"; return 4; }
  for i in $(seq 1 240); do curl -s -m 3 "$AGG_URL/health" | grep -q ok && break; sleep 5; done
  curl -s -m 3 "$AGG_URL/health" | grep -q ok || { log "NOHEALTH $tag"; return 5; }
  grep -aE "GEOMETRY|KV pool sizing device=CUDA0|host tier|expert cache layers|looped core" f6/s88$tag.boot.log \
    | tail -4 | cut -c1-170 | sed 's/^/S88   /'
  for r in $(seq 1 "$REPS"); do
    log "$tag rep $r"
    AGG_SEED=20261208 AGG_BANDS=$bands AGG_OUT="f6/s88-$tag-r$r.jsonl" \
      python3.11 -u eval/aggarm8.py "s88$tag-r$r" "$WIN" 400 2>&1 | tee "f6/s88-$tag-r$r.log" \
      | grep -aE "^agg|^band|C[0-9]|TTFT|ptok" | tail -14 | sed 's/^/S88   /'
  done
  bash legion-lane.sh "$cards" stop > f6/s88.stop.log 2>&1
  drain
}

wait_quiet
eng_pid && { log "FATAL engine survived the gate"; exit 3; }
for arm in $ARMS; do
  case "$arm" in
    A) ladder 4 /data/work/legion/lane.env     "$TIER_FOUR" A "${S88_BANDS_A:-1,2,4}" ;;
    B) ladder 6 /data/work/legion/eval/lane.env.six "$TIER_SIX"  B "${S88_BANDS_B:-1,2,4,6}" ;;
    *) log "unknown arm $arm" ;;
  esac
done
log "arms done"
