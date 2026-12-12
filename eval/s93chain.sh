#!/bin/bash
# s93chain.sh - the cold-storm collar A/B on the 6-card production shape (docs 59.23 queue).
#
# Question: when six brand-new deep sessions arrive together (the agent fork wave the
# production log keeps showing), does `--admit-gather-ms 5` - admitting the burst into one
# step instead of one leader + stragglers - shorten the storm wall and lift the tg of the
# warm streams that have to live through it? s93storm.py carries the readout: baseline /
# during / after probe rounds around each storm.
#
# Arms: base = the promoted env as-is; gather5 = base + --admit-gather-ms 5. Alternating
# boots (A B A B), >=2 storms per boot with different CS_SEED (fresh corpora per storm,
# coldstorm contract), first storm of the first boot dropped by the reader, medians rule.
# Fresh conv-tier per arm so the leader never hydrates the other arm's corpus.
#
# env: S93_CARDS (6) S93_ARMS ("base gather5") S93_STORMS (2) S93_BOOTS (2) S93_N (6)
#      S93_WIN (262144) S93_GEN (400) S93_RESTORE (1) S93_QUIET_S (180) S93_MAXWAIT_S (7200)
set -uo pipefail
cd /data/work/legion || exit 2
CARDS=${S93_CARDS:-6}
ARMS=${S93_ARMS:-"base gather5"}
STORMS=${S93_STORMS:-2}
BOOTS=${S93_BOOTS:-2}
WIN=${S93_WIN:-262144}
GEN=${S93_GEN:-400}
N=${S93_N:-6}
RESTORE=${S93_RESTORE:-1}
export LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export LB_URL=http://127.0.0.1:8099 LB_MODEL=qwen3.8-flash-next-test
key() { sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
log() { echo "S93 $* $(date -Is)"; }
eng_pid() { local p; p=$(pgrep -f "^/data/work/legion/bin.* serve" | head -1); [ -n "$p" ] || return 1; echo "$p"; }
drain() { local i b; for i in $(seq 1 30); do
    b=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2+0>1024{c++} END{print c+0}')
    [ "${b:-1}" = 0 ] && return 0; sleep 5; done; log "WARN $b card(s) still busy"; }
restore() {
  rc=$?; trap - EXIT
  bash legion-lane.sh "$CARDS" stop >/dev/null 2>&1; drain
  [ "$RESTORE" = 1 ] || { log "exit rc=$rc without restoring"; return; }
  unset LEGION_PORT LEGION_HOST_BIND LB_URL
  bash legion-lane.sh "$CARDS" restart > f6/s93.reprod.log 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok \
    && { bash eval/parchive.sh "s93-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1; log "production back"; } \
    || log "PRODUCTION DOWN - f6/s93.reprod.log"
}
trap restore EXIT
quiet() {  # the standing lane discipline: idle before the lane is taken
  local k s1 s2 waited=0; k=$(key)
  while eng_pid >/dev/null; do
    s1=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
         | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
    sleep "${S93_QUIET_S:-180}"; waited=$((waited+${S93_QUIET_S:-180}))
    s2=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
         | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
    if [ -n "$s1" ] && [ "$s1" = "$s2" ] && [ "${s1%% *}" = 0 ]; then log "quiet after ${waited}s"; return 0; fi
    log "quiet: busy ($s1 -> $s2)"; [ $waited -gt "${S93_MAXWAIT_S:-7200}" ] && { log "GIVEUP"; exit 7; }
  done
}
quiet
seed=20261400
for b in $(seq 1 "$BOOTS"); do
  for a in $ARMS; do
    bash legion-lane.sh "$CARDS" stop > f6/s93.stop.log 2>&1; drain
    case $a in
      base) EXTRA="" ;;
      gather5) EXTRA="--admit-gather-ms 5" ;;
      async) EXTRA="--long-dataflow-async" ;;
      *) log "FATAL unknown arm $a"; exit 3 ;;
    esac
    rm -rf "/data/cache/conv-tier-s93-$a"; mkdir -p "/data/cache/conv-tier-s93-$a"
    BASE=$(python3.11 eval/prodbase.py f6/prod.argv.raw) || exit 4
    LEGION_ARM="$BASE --conv-disk /data/cache/conv-tier-s93-$a $EXTRA" \
      bash legion-lane.sh "$CARDS" restart > "f6/s93-b${b}-${a}.boot.log" 2>&1 || { log "BOOTFAIL $a"; exit 5; }
    for i in $(seq 1 240); do curl -s -m 3 "$LB_URL/health" | grep -q ok && break; sleep 5; done
    curl -s -m 3 "$LB_URL/health" | grep -q ok || { log "NOHEALTH $a"; exit 6; }
    LOG=$(ls -t logs/legion-$CARDS-*.log | head -1)
    grep -a "memory plan part=" "$LOG" | tail -3 | sed 's/^/S93   /'
    log "boot $b arm $a up: $LOG (arm: ${EXTRA:-base})"
    for s in $(seq 1 "$STORMS"); do
      CS_SEED=$((seed + b * 100 + s)) S93_N=$N S93_GEN=$GEN AB_TIMEOUT=3600 \
        python3.11 -u eval/s93storm.py "s93-b${b}-${a}-s${s}" "$WIN" \
        > "f6/s93-b${b}-${a}-s${s}.json" 2> "f6/s93-b${b}-${a}-s${s}.err"
      python3.11 - "$b" "$a" "$s" <<'PY' || true
import json, sys
b, a, s = sys.argv[1:4]
d = json.load(open(f"f6/s93-b{b}-{a}-s{s}.json"))
st = d["storm"]
print("S93   storm %s/%s/%s wall=%.0fs agg=%.1f tg=%s errs=%d during=%s" % (
    b, a, s, st["wall"], st["agg"], st["tg_all"], st["errs"],
    [round(min([p["tg"] for p in r["probes"] if p.get("tg")] or [0.0]), 1) for r in d["during"][:3]]))
PY
    done
    seed=$((seed + 1000))
  done
done
log "s93 chain done"
