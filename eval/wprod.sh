#!/bin/bash
# wprod - one production window, executed without improvising at the keyboard.
#
# S66's floor and the UD -> NVFP4 decision both need the 4-card shape, and both mean restarting the
# box's serving process. The part that has gone wrong before is the sequence, not the measurement:
# the arm's env drifting from production's, or the restore being remembered late. This keeps one
# snapshot and one restore path.
#
#   eval/wprod.sh snapshot                    record what production is running now
#   eval/wprod.sh restart <bin> [extra...]    serve production's argv from <bin> (+ extras), port 8090
#   eval/wprod.sh bench <bin> <port> [extra]  same argv on another port, so traffic cannot reach it
#   eval/wprod.sh restore                     back to the snapshot, and prove /health
#
# `bench` exists because the way to keep production traffic out of a measurement is to stop the
# serving process and start the arm somewhere else - not to firewall the port. The snapshot is
# /data/work/legion/prod-state.sh; the arm's env is written beside lane.env as lane.env.wprod.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
STATE=/data/work/legion/prod-state.sh
ARMLANE=/data/work/legion/lane.env.wprod
CARDS=${WPROD_CARDS:-4}
PRODBIN_DEFAULT=/data/work/legion/bin-hgate
TOOLS=${WPROD_TOOLS:-/data/work/legion-src-tier/tools/ac922}

say() { echo "$(date +%H:%M:%S) $*"; }
log() { ls -t logs/legion-$CARDS-*.log 2>/dev/null | head -1; }
health() { curl -s -m 8 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$1/health" 2>/dev/null; }
key() { bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"'; }
prodreq5() {
  local lg cut; lg=$(log); [ -n "$lg" ] || { echo 0; return; }
  cut=$(date -u -d '-5 minutes' +%Y-%m-%dT%H:%M:%S)
  awk -v c="$cut" '/request done/ && substr($0,1,19) >= c {n++} END {print n+0}' "$lg" 2>/dev/null
}

wait_ready() {  # wait_ready <port> <log>: geometry gate, then health, then say what the boot says
  local port=$1 lg=$2 p
  for p in $(seq 1 90); do
    grep -q "GEOMETRY-PASS\|listening on" "$lg" 2>/dev/null && break
    sleep 5
  done
  [ "$(health "$port")" = "200" ] || return 1
  grep -m1 "GEOMETRY-PASS" "$lg" 2>/dev/null | cut -c1-200 | sed 's/^/   /'
  grep -m1 "listening on" "$lg" 2>/dev/null | cut -c1-160 | sed 's/^/   /'
  grep -m2 -E "memory plan part=.host" "$lg" 2>/dev/null | cut -c1-200 | sed 's/^/   /'
  return 0
}

case ${1:-} in
  snapshot)
    # The class has to carry the dot: the production binary is `bin-wsprod.new`, and a pattern
    # without it matches nothing, so the snapshot silently fell back to PRODBIN_DEFAULT and
    # `restore` would have booted a binary that is no longer the live one.
    pid=$(pgrep -f "bin-[a-z0-9.-]* serve" | head -1)
    bin=$(tr '\0' '\n' < /proc/$pid/cmdline 2>/dev/null | grep -m1 "^/data/work/legion/bin-")
    lg=$(log)
    { echo "# production snapshot $(date -Is)"; echo "export WPROD_BIN=${bin:-$PRODBIN_DEFAULT}"; } > "$STATE"
    chmod 644 "$STATE"
    say "snapshot pid=$pid bin=${bin:-?} log=${lg:-none} bin_sha=$(cat ${bin}.sha 2>/dev/null) req5m=$(prodreq5)"
    say "write the arm's extra flags as: eval/wprod.sh restart <bin> --flag ..."
    ;;

  restart)
    shift
    [ -f "$STATE" ] || { say "FATAL no snapshot - run: eval/wprod.sh snapshot first"; exit 2; }
    bin=$1; shift || true
    . "$STATE"
    cp lane.env "$ARMLANE"
    { echo "# wprod $(date -Is) bin=$bin extra=$*"; echo "export LEGION_BIN=$bin";
      [ $# -gt 0 ] && echo "export LEGION_EXTRA=\"\$LEGION_EXTRA $*\""; } >> "$ARMLANE"
    say "stopping production (req5m=$(prodreq5))"
    "$LANE" $CARDS stop > /dev/null 2>&1
    sleep 6
    LEGION_LANE_ENV="$ARMLANE" "$LANE" $CARDS start > /tmp/wprod-boot.out 2>&1 || { say "BOOT-FAIL"; tail -12 /tmp/wprod-boot.out; exit 3; }
    lg=$(log)
    wait_ready 8090 "$lg" || { say "NOT-HEALTHY after boot - log $(log)"; exit 4; }
    say "restarted bin=$bin port=8090 log=$lg sha=$(cat ${bin}.sha 2>/dev/null)"
    if [ "${WPROD_SHUTTER:-0}" = 1 ]; then
      # det x3 on the six fixed prompts; the shas are compared against the previous boot's, not
      # against each other - within one boot determinism is trivial
      LB_API_KEY=$(key) python3.11 $TOOLS/det3.py 2>&1 | tail -4 | sed 's/^/   det3 /'
    fi
    say "traffic can reach it now; to hand back: eval/wprod.sh restore"
    ;;

  bench)
    shift
    bin=$1; port=$2; shift 2 || true
    [ -f "$STATE" ] || { say "FATAL no snapshot - run: eval/wprod.sh snapshot first"; exit 2; }
    say "production is stopped for the measurement, not firewalled (req5m=$(prodreq5))"
    "$LANE" $CARDS stop > /dev/null 2>&1
    sleep 6
    cp lane.env "$ARMLANE"
    # An arm usually changes the engine's argv, but some arms have to change the lane's own
    # environment. `ENV:NAME=value` tokens become export lines in the arm lane file instead of
    # arguments: LEGION_STRIP removes a base flag so the engine falls back to its automatic
    # sizing, which no amount of repeating the flag can reach (S69.4 - the lane always passes
    # --kv-host-tokens, so the per-node rule that reads MemFree has never run on this box).
    argv=()
    envl=""
    for a in "$@"; do
      case $a in
        ENV:*) _kv=${a#ENV:}; envl="$envl export ${_kv%%=*}=\"${_kv#*=}\";" ;;
        *) argv+=("$a") ;;
      esac
    done
    { echo "# wprod bench $(date -Is) bin=$bin port=$port extra=${argv[*]:-} env=${envl:-none}";
      echo "export LEGION_BIN=$bin";
      echo "export LEGION_PORT=$port"; echo "export LEGION_HOST_BIND=127.0.0.1";
      [ -n "$envl" ] && echo "$envl";
      [ ${#argv[@]} -gt 0 ] && echo "export LEGION_EXTRA=\"\$LEGION_EXTRA ${argv[*]}\""; } >> "$ARMLANE"
    LEGION_LANE_ENV="$ARMLANE" "$LANE" $CARDS start > /tmp/wprod-boot.out 2>&1 || { say "BOOT-FAIL"; tail -12 /tmp/wprod-boot.out; exit 3; }
    lg=$(log)
    wait_ready "$port" "$lg" || { say "NOT-HEALTHY after boot - log $(log)"; exit 4; }
    say "bench arm up: port=$port bin=$bin log=$lg (production stays down until: eval/wprod.sh restore)"
    ;;

  restore)
    [ -f "$STATE" ] || { say "FATAL no snapshot"; exit 2; }
    . "$STATE"
    "$LANE" $CARDS stop > /dev/null 2>&1
    sleep 6
    "$LANE" $CARDS start > /tmp/wprod-boot.out 2>&1 || { say "BOOT-FAIL"; tail -12 /tmp/wprod-boot.out; exit 3; }
    lg=$(log)
    wait_ready 8090 "$lg" || { say "NOT-HEALTHY - log $(log)"; exit 4; }
    running=$(tr '\0' '\n' < /proc/$(pgrep -f "bin-[a-z0-9.-]* serve" | head -1)/cmdline 2>/dev/null | grep -m1 "^/data/work/legion/bin-")
    [ "$running" = "$WPROD_BIN" ] || say "NOTE restored $running, snapshot said $WPROD_BIN"
    say "PROD-HEALTH $(health 8090) bin=$running log=$lg"
    ;;

  *) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//' ; exit 2 ;;
esac
