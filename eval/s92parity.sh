#!/bin/bash
# s92parity.sh - the UD-vs-NVFP4 paired baseline on the promoted geometry (docs 59.21).
#
# Why boots and not one boot: the model is a boot property, so the instrument's +-15% boot drift
# can only be hedged by ALTERNATING the arms (A B A B) across >=2 boots each, medians of >=2 reps
# per boot, first read dropped. Every same-boot pair we have (2-card C1: 37.56 vs 37.49) says tg
# parity; this settles it on the production shape, where the PP side is the open half.
#
# Arms: nvf4 = the promoted model as-is; ud = Qwen3.8-Flash-Next-UD-Q4_K_XL (same drafter, same
# geometry translation, FRESH tier per arm so no arm ever reads the other's hydration).
# Readout per arm: warm wall + pp agg (aggarm8), the ladder (C1/C2/C4[/C6]), the fused-lane step
# trace (a small step on the fused expert op), and the boot memory plan (part= lines).
#
# env: S92_CARDS (6), S92_ARMS ("nvf4 ud"), S92_REPS (2), S92_BOOTS (2), S92_RESTORE (1),
#      S92_QUIET_S (180), S92_MAXWAIT_S (7200)
set -uo pipefail
cd /data/work/legion || exit 2
CARDS=${S92_CARDS:-6}
ARMS=${S92_ARMS:-"nvf4 ud"}
REPS=${S92_REPS:-2}
BOOTS=${S92_BOOTS:-2}
WIN=${S92_WIN:-262144}
BANDS=${S92_BANDS:-"1,2,4"}
[ "$CARDS" = 6 ] && BANDS=${S92_BANDS:-"1,2,4,6"}
RESTORE=${S92_RESTORE:-1}
MODEL_DIR=${LEGION_MODEL_DIR:-/data/models/LLM/legion-models}
MNVF=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
MUD=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
export LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AGG_URL=http://127.0.0.1:8099
export AGG_MODEL=qwen3.8-flash-next-test
key() { sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
log() { echo "S92 $* $(date -Is)"; }
eng_pid() { local p; p=$(pgrep -f "^/data/work/legion/bin.* serve" | head -1); [ -n "$p" ] || return 1; echo "$p"; }
drain() { local i b; for i in $(seq 1 30); do
    b=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2+0>1024{c++} END{print c+0}')
    [ "${b:-1}" = 0 ] && return 0; sleep 5; done; log "WARN $b card(s) still busy"; }
restore() {
  rc=$?; trap - EXIT
  bash legion-lane.sh "$CARDS" stop >/dev/null 2>&1; drain
  [ "$RESTORE" = 1 ] || { log "exit rc=$rc without restoring"; return; }
  unset LEGION_PORT LEGION_HOST_BIND
  bash legion-lane.sh "$CARDS" restart > f6/s92.reprod.log 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok \
    && { bash eval/parchive.sh "s92-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1; log "production back"; } \
    || log "PRODUCTION DOWN - f6/s92.reprod.log"
}
trap restore EXIT
quiet() {  # the standing lane discipline: idle before the lane is taken
  local k s1 s2 waited=0; k=$(key)
  while eng_pid >/dev/null; do
    s1=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
         | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
    sleep "${S92_QUIET_S:-180}"; waited=$((waited+${S92_QUIET_S:-180}))
    s2=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
         | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
    if [ -n "$s1" ] && [ "$s1" = "$s2" ] && [ "${s1%% *}" = 0 ]; then log "quiet after ${waited}s"; return 0; fi
    log "quiet: busy ($s1 -> $s2)"; [ $waited -gt "${S92_MAXWAIT_S:-7200}" ] && { log "GIVEUP"; exit 7; }
  done
}
quiet
seed=20261320
for b in $(seq 1 "$BOOTS"); do
  for a in $ARMS; do
    bash legion-lane.sh "$CARDS" stop > f6/s92.stop.log 2>&1; drain
    case $a in
      nvf4) MO=$MNVF ;;
      ud)   MO=$MUD ;;
      *) log "FATAL unknown arm $a"; exit 3 ;;
    esac
    rm -rf "/data/cache/conv-tier-s92-$a"; mkdir -p "/data/cache/conv-tier-s92-$a"
    BASE=$(python3.11 eval/prodbase.py f6/prod.argv.raw) || exit 4
    { echo ". /data/work/legion/lane.env"; echo "export LEGION_MODEL=$MO"; } > "f6/lane.env.s92-$a"
    LEGION_LANE_ENV=/data/work/legion/f6/lane.env.s92-$a \
    LEGION_ARM="$BASE --conv-disk /data/cache/conv-tier-s92-$a" \
      bash legion-lane.sh "$CARDS" restart > "f6/s92-b${b}-${a}.boot.log" 2>&1 || { log "BOOTFAIL $a"; exit 5; }
    for i in $(seq 1 240); do curl -s -m 3 "$AGG_URL/health" | grep -q ok && break; sleep 5; done
    curl -s -m 3 "$AGG_URL/health" | grep -q ok || { log "NOHEALTH $a"; exit 6; }
    LOG=$(ls -t logs/legion-$CARDS-*.log | head -1)
    grep -a "memory plan part=" "$LOG" | tail -5 | sed 's/^/S92   /'
    log "boot $b arm $a up: $LOG"
    for r in $(seq 1 "$REPS"); do
      AGG_SEED=$((seed + b * 100 + r)) AGG_BANDS=$BANDS AGG_OUT="f6/s92-b${b}-${a}-r${r}.jsonl" \
        python3.11 -u eval/aggarm8.py "s92-b${b}-${a}-r${r}" "$WIN" 400 > "f6/s92-b${b}-${a}-r${r}.log" 2>&1
      grep -aE "warm wall|: agg" "f6/s92-b${b}-${a}-r${r}.log" | tail -6 | sed 's/^/S92   /'
    done
    grep -ac "a small step on the fused expert op" "$LOG" | sed 's/^/S92   fused-small-step-hits=/'
    seed=$((seed + 1000))
  done
done
log "parity done"
