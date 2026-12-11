#!/bin/bash
# s90sweep.sh - the let-way share, swept inside ONE boot, on a cold full-window storm (docs 59.18).
#
# Why this is the next experiment and not another boot pair: the engine exposes
# LEGION_DECODE_WALL_SHARE_FILE, which it re-reads every step, and the upstream comment says exactly
# why - "this box drifts +-15% boot to boot on an identical fixture, so a ladder that wants to tell
# 45 from 0 needs its arms inside one boot". Every share conclusion we have ever written was two
# boots apart, which is the resolution limit of the instrument.
#
# Two constraints the fixture has to respect, both from the same code:
#   - the gates (MIN_ROWS, COLD_MIN_TOKENS) are boot-valued, so an arm only sees the share if its
#     rows still owe >= 65536 uncached tokens => each arm needs a FRESH corpus (AGG_SEED per arm).
#     Reusing the tier would silently measure share=0 four times.
#   - the share is non-bitwise (fewer shared step sums per round), so answers are not comparable
#     across arms; only rates are, and the quality gates still apply before any promotion.
#
# Readout per arm: the ladder line (agg C1/C2/C4) and the engine's own "decode wall ledger"
# (grants, rows, wall_ms, max_budget_ms) - the ledger is what turns "share=90 is configured" into
# "share=90 opened N times at R rows and spent W seconds", which no lane has ever been able to say.
#
# env: S90_SHARES (default "90 45 0"), S90_WIN (262144), S90_BANDS (1,2,4), S90_RESTORE (1)
set -uo pipefail
cd /data/work/legion || exit 2
SHARES=${S90_SHARES:-"90 45 0"}
WIN=${S90_WIN:-262144}
BANDS=${S90_BANDS:-1,2,4}
RESTORE=${S90_RESTORE:-1}
SW=f6/wshare.txt
TIER=/data/cache/conv-tier-s90
export LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AGG_URL=http://127.0.0.1:8099
export AGG_MODEL=qwen3.8-flash-next-test
export LEGION_DECODE_WALL_SHARE_FILE=/data/work/legion/$SW
key() { sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
log() { echo "S90 $* $(date -Is)"; }
eng_pid() { local p; p=$(pgrep -f "^/data/work/legion/bin.* serve" | head -1); [ -n "$p" ] || return 1; echo "$p"; }
drain() { local i b; for i in $(seq 1 30); do
    b=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2+0>1024{c++} END{print c+0}')
    [ "${b:-1}" = 0 ] && return 0; sleep 5; done; log "WARN $b card(s) still busy"; }
restore() {
  rc=$?; trap - EXIT
  bash legion-lane.sh 4 stop >/dev/null 2>&1; drain
  [ "$RESTORE" = 1 ] || { log "exit rc=$rc without restoring"; return; }
  bash legion-lane.sh 4 restart > f6/s90.reprod.log 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok \
    && { bash eval/parchive.sh "s90-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1; log "production back"; } \
    || log "PRODUCTION DOWN - f6/s90.reprod.log"
}
trap restore EXIT
quiet() {  # same discipline as s87/s88: production must be idle before the lane is taken
  local k s1 s2 waited=0; k=$(key)
  while eng_pid >/dev/null; do
    s1=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
         | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
    sleep "${S90_QUIET_S:-180}"; waited=$((waited+${S90_QUIET_S:-180}))
    s2=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
         | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
    if [ -n "$s1" ] && [ "$s1" = "$s2" ] && [ "${s1%% *}" = 0 ]; then
      log "quiet: open after ${waited}s"; return 0
    fi
    log "quiet: busy ($s1 -> $s2), $waited s"
    [ $waited -gt "${S90_MAXWAIT_S:-7200}" ] && { log "GIVEUP: busy ${waited}s, production untouched"; exit 7; }
  done
  log "quiet: nothing running on the lane"
}
quiet
bash legion-lane.sh 4 stop > f6/s90.stopprod.log 2>&1; drain
eng_pid >/dev/null && { log "FATAL an engine survived the stop"; exit 3; }

# boot once on production's shape; the sweep file is exported so the child inherits it
BASE=$(python3.11 eval/prodbase.py f6/prod.argv.raw) || exit 4
echo "${SHARES%% *}" > "$SW"
rm -rf "$TIER"; mkdir -p "$TIER"
log "booting one lane at share=$(cat $SW) with $TIER"
bash legion-lane.sh 4 restart > f6/s90.boot.log 2>&1 || { log "BOOTFAIL: $(grep -aE 'REFUSED|[Ee]rror' f6/s90.boot.log | head -2 | cut -c1-140)"; exit 5; }
for i in $(seq 1 240); do curl -s -m 3 "$AGG_URL/health" | grep -q ok && break; sleep 5; done
curl -s -m 3 "$AGG_URL/health" | grep -q ok || { log "NOHEALTH"; exit 6; }
LOG=$(ls -t logs/legion-4-*.log | head -1)
log "lane up: $LOG"

i=0
for s in $SHARES; do
  i=$((i+1))
  echo "$s" > "$SW"; sleep 2
  log "arm share=$s (corpus seed $((20261290 + i * 7)))"
  AGG_SEED=$((20261290 + i * 7)) AGG_BANDS=$BANDS AGG_OUT="f6/s90-sh$s.jsonl" \
    python3.11 -u eval/aggarm8.py "s90-sh$s" "$WIN" 400 > "f6/s90-sh$s.log" 2>&1
  grep -aE "warm[0-9]|agg|: agg|C[0-9]" "f6/s90-sh$s.log" | tail -8 | sed 's/^/S90   /'
  grep -a "decode wall ledger" "$LOG" | tail -3 | sed -E 's/.*window_s=([0-9]+) grants=([0-9]+) rounds=([0-9]+) ms=([0-9]+) max_budget_ms=([0-9]+) max_rows=([0-9]+) share=([0-9]+).*/S90   ledger win=\1s grants=\2 rounds=\3 wall=\4ms maxbudget=\5ms rows=\6 share=\7/' | tail -3
  log "arm share=$s done"
done
log "sweep done"
