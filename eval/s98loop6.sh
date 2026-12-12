#!/bin/bash
# s98loop6.sh - loop vs non-loop, paired, on the CURRENT 6-card production shape:
# bin-pkey + shared MTP + WS90/MIN_ROWS1/COLD16384 + budget 6 windows (boot 133008 lineage).
# §53's matrix was no-spec on 4 cards; §57.2 looped but predates the shared-MTP tail lines.
# This chain answers the open question "what is the loop tax on the shape production runs today".
# Each arm: fresh boot on 127.0.0.1:8099, own conv-tier, fullwindow C1/C2/C4 (gen 512, total 262144)
# through eval/6cap.sh. Handback restores the production lane on 8090 (trap, always).
set -uo pipefail
cd /data/work/legion || exit 2
CARDS=${S98_CARDS:-6}
RESTORE=${S98_RESTORE:-1}
NS=${S98_NS:-"1 2 4"}
LOOPDIR=/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2
DRAFT_LOOP=/data/models/LLM/legion-models/mtp-qfn-loop64-Q8_0.gguf
mkdir -p f6/s98
key() { grep -oE "sk-lm-[A-Za-z0-9:_-]+" /data/work/legion/lane.env | head -1; }
cp lane.env f6/s98/lane.env
export LEGION_LANE_ENV=/data/work/legion/f6/s98/lane.env
export PORT=8099 LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AB_URL=http://127.0.0.1:8099 LB_URL=http://127.0.0.1:8099
export AB_MODEL=qwen3.8-flash-next-test AB_TIMEOUT=3600
export LEGION_API_KEY=$(key) LB_API_KEY=$(key)
log() { echo "S98 $* $(date -Is)"; }
eng_pid() { pgrep -f "^/data/work/legion/bin.* serve" | head -1; }
drain() { local i b; for i in $(seq 1 30); do
    b=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2+0>1024{c++} END{print c+0}')
    [ "${b:-1}" = 0 ] && return 0; sleep 5; done; log "WARN $b card(s) still busy"; }
restore() {
  rc=$?; trap - EXIT
  bash legion-lane.sh "$CARDS" stop >/dev/null 2>&1; drain
  [ "$RESTORE" = 1 ] || { log "exit rc=$rc without restoring"; return; }
  unset LEGION_LANE_ENV PORT LEGION_PORT LEGION_HOST_BIND AB_URL LB_URL LEGION_API_KEY LB_API_KEY
  bash legion-lane.sh "$CARDS" restart > f6/s98.reprod.log 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok \
    && { bash eval/parchive.sh "s98-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1; log "production back"; } \
    || log "PRODUCTION DOWN - f6/s98.reprod.log"
}
trap restore EXIT
quiet() {
  local k s1 s2 waited=0; k=$(key)
  while eng_pid >/dev/null; do
    s1=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
      | awk '/^legion_requests_in_flight /{a=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s",a,d}')
    sleep 120
    s2=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
      | awk '/^legion_requests_in_flight /{a=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s",a,d}')
    if [ -n "$s1" ] && [ "$s1" = "$s2" ] && [ "${s1%% *}" = 0 ]; then log "quiet after ${waited}s"; return 0; fi
    log "quiet: busy ($s1 -> $s2)"; waited=$((waited+120))
    [ $waited -gt 1800 ] && { log "GIVEUP"; exit 7; }
  done
  log "no engine up (production was down) - proceeding"
}
wait_health() { local u=$1; for i in $(seq 1 260); do curl -s -m 3 "$u/health" | grep -q ok && return 0; sleep 5; done; return 1; }

quiet
BASE=$(python3.11 eval/prodbase.py f6/prod.argv.raw) || exit 4
log "base carried $(echo "$BASE" | wc -w) words"
for arm in N L; do
  case $arm in
    N) A="--conv-disk /data/cache/conv-tier-s98n"; T=/data/cache/conv-tier-s98n;;
    L) A="--loop $LOOPDIR --loop-depth 2 --spec-draft $DRAFT_LOOP --spec-depth-stop 1 --conv-disk /data/cache/conv-tier-s98l"
       T=/data/cache/conv-tier-s98l;;
  esac
  log "arm $arm: stop+drain+fresh tier"
  bash legion-lane.sh "$CARDS" stop > f6/s98/stop$arm.log 2>&1; drain
  rm -rf "$T"; mkdir -p "$T"
  LEGION_ARM="$BASE $A" bash legion-lane.sh "$CARDS" restart > f6/s98/boot$arm.log 2>&1 \
    || { log "BOOTFAIL $arm - f6/s98/boot$arm.log"; exit 5; }
  wait_health "$AB_URL" || { log "NOHEALTH $arm"; exit 6; }
  LOG=$(ls -t logs/legion-$CARDS-*.log | head -1)
  log "arm $arm up: $LOG looped=$(grep -acm1 'looped core' "$LOG") geo=$(grep -ac 'GEOMETRY-PASS' "$LOG") superseded=$(grep -ac 'superseded' f6/s98/boot$arm.log)"
  grep -a "memory plan" "$LOG" | tail -1 | cut -c1-150 | sed 's/^/S98   /'
  for n in $NS; do
    log "$arm fullwindow n=$n start"
    bash eval/6cap.sh $n 512 > "f6/s98/6cap$arm-n$n.log" 2>&1; rc=$?
    fw=$(ls -t f6/fw*.fw 2>/dev/null | head -1); [ -n "$fw" ] && mv -f "$fw" "f6/s98/fw$arm-n$n.fw"
    sm=$(ls -t f6/fw*.samples 2>/dev/null | head -1); [ -n "$sm" ] && mv -f "$sm" "f6/s98/fw$arm-n$n.samples"
    grep -aE "RESULT|FULLWINDOW|agg|tg_med|peak_mib" "f6/s98/fw$arm-n$n.fw" 2>/dev/null | tail -10 | cut -c1-160 | sed "s|^|S98   $arm n$n |"
    log "$arm n=$n rc=$rc"
  done
done
log "s98 chain done"
