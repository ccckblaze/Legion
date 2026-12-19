#!/bin/bash
# legion-lane.sh <2|4|6> <start|stop|restart|status>  - AC922 Legion lane, S7 production shape.
#
# Shape of record 2026-11-25 02:0x (docs/ac922-perf-seconddev.md SS11, gates green):
#   q8 KV + VRAM pool 262144 + host tier 786432, heat-pass 1, batch-tokens 4096,
#   groups = cards / min-group 1, micro 1024, long-batch 16384,
#   prefix cache ON (states 4, interval 8192).  123K C4 reburst agg 129.4,
#   full-window 262K C4 agg 86.2, poison55 uniform, needle x3 + acc 6/6 + det sha equal.
# Every tunable is an env override so a wave can boot arms without editing the file.
LANE_ENV=${LEGION_LANE_ENV:-/data/work/legion/lane.env}
# A wave passes its arm delta as LEGION_EXTRA, but lane.env re-exports that name and
# would silently drop the arm, so every arm would boot the production shape.  Keep the
# inherited value and append it after the production defaults: the last-wins dedupe in
# start() then gives the arm the flag.  LEGION_ARM is the explicit alternative channel.
INHERITED_EXTRA=${LEGION_EXTRA:-}
ARM=${LEGION_ARM:-}
[ -r "$LANE_ENV" ] && . "$LANE_ENV"
set -uo pipefail

BIN=${LEGION_BIN:-/data/work/legion-src/target/release/legion}
MODEL_DIR=${LEGION_MODEL_DIR:-/data/work/legion-models}
MODEL=${LEGION_MODEL:-Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}
DRAFTER=${LEGION_DRAFTER:-mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf}
USE_DRAFTER=${LEGION_USE_DRAFTER:-0}
SPEC_MODE=${LEGION_SPEC_MODE:-draft}
LOGD=${LEGION_LOGD:-/data/work/legion/logs}
PORT=${LEGION_PORT:-8090}
# A bench boot has to be unreachable by anything that already knows the lane.  On 2026-12-03 a
# four-card measurement boot on its own port still took requests that were not the fixture's
# (prompt_tokens 13345/53296 against an 8192/32768-token ladder), because `serve` binds 0.0.0.0 and
# the port was reachable from the VPN and from whatever forwards the test model name.  Deep-window
# arms then measured queueing against a stranger's context.  Loopback plus a port nobody was told
# about is the only claim that does not depend on the firewall.
HOST_BIND=${LEGION_HOST_BIND:-0.0.0.0}
CTX=${LEGION_CTX:-262144}
KV_VRAM=${LEGION_KV_VRAM:-262144}
KV_HOST=${LEGION_KV_HOST:-}
CACHE_K=${LEGION_CACHE_TYPE_K:-q8_0}
CACHE_V=${LEGION_CACHE_TYPE_V:-q8_0}
PIPE_MIN_GROUP=${LEGION_PIPE_MIN_GROUP:-1}
PREFIX_STATES=${LEGION_PREFIX_STATES:-4}
PREFIX_INTERVAL=${LEGION_PREFIX_INTERVAL:-8192}
LONG_BATCH=${LEGION_LONG_BATCH:-16384}
LONG_ALONE=${LEGION_LONG_ALONE:-}
LONG_MICRO=${LEGION_LONG_MICRO:-1024}
SPEC_K=${LEGION_SPEC_K:-}
MAX_SEQS=${LEGION_MAX_SEQS:-16}
MAXB=${LEGION_MAX_BATCH:-4096}
EXTRA="${LEGION_EXTRA:-} $INHERITED_EXTRA $ARM"
STATE=${LEGION_STATE:-/tmp/legion-lane.state}
# Not /tmp. A reboot (or a tmp cleaner) clears the pidfile while the engine is still holding its
# cards: `stop` then finds nothing, the process becomes an unkillable-by-name orphan, and the next
# boot fails the busy check - which is how the 2-card lane leaked GPUs on 2026-11-30. A stale file
# is worse than a missing one, because PIDs get reused: hence the identity check in live_pid().
PIDF=${LEGION_PIDF:-$LOGD/lane-PLACE.pid}
HEALTH_TIMEOUT=${HEALTH_TIMEOUT:-3600}

# The claim guard's knobs: how often it samples, and off.  A takeover costs a boot's worth of
# measurements, so the alarm also lands in one file the archive can grep.
GUARD=${LEGION_GUARD:-1}
GUARD_S=${LEGION_GUARD_S:-15}
ALARMS=${LEGION_ALARMS:-$LOGD/alarms.log}

CARDS=${1:-}; ACTION=${2:-start}
# Absolute path to this script.  The guard re-enters it through `env`, which resolves a bare name
# against PATH and not the caller's cwd: launched as `bash legion-lane.sh 4 restart` from the lane
# directory, the guard died at once with env: 'legion-lane.sh': No such file or directory, and
# status reported guard=DEAD on a lane nobody was watching (2026-11-30 22:47, AC922 #435.8).
SELF=$(readlink -f "$0" 2>/dev/null || echo "$0")
[ -n "$CARDS" ] && PIDF=${PIDF/PLACE/$CARDS}
[ -n "$CARDS" ] || { echo "usage: $0 <2|4|6> <start|stop|restart|status>" >&2; exit 2; }
mkdir -p "$LOGD"

case "$CARDS" in
  2) GPUS=${LEGION_GPUS:-2,5} ;;
  4) GPUS=${LEGION_GPUS:-0,1,3,4} ;;
  6) GPUS=${LEGION_GPUS:-0,1,2,3,4,5} ;;
  *) echo "cards must be 2, 4 or 6" >&2; exit 2 ;;
esac
[ -n "$KV_HOST" ] || KV_HOST=$(( CARDS >= 6 ? 1310720 : 786432 ))
# lane.env is one file serving both lanes, and its LEGION_KV_HOST is sized for production. A
# development boot on two cards inheriting the four-card host tier walked into
# "out of VRAM for a step's compute buffer ... allocating it in unified memory" on an 8K prompt
# (AC922, 2026-12-01 09:09) - the tier the lane was never sized for. Two cards keep two cards'
# shape, out loud.
if [ "$CARDS" -le 2 ] && [ "${KV_HOST:-0}" -gt 786432 ]; then
  echo "start: kv_host $KV_HOST exceeds the 2-card shape, using 786432"
  KV_HOST=786432
fi

LOG=$LOGD/legion-$CARDS-$(date +%Y%m%d-%H%M%S).log

# The lane's pid, proven by what the process actually is. Empty and non-zero when no such lane
# runs. Two sources, in order of trust: the pidfile if the process behind it really is a legion
# serve of THIS card count, then a search by card count - which is what recovers a boot whose
# pidfile went away with /tmp. Matching `--gpus $CARDS` rather than `--port $PORT` matters: a dev
# boot that forgot its own lane.env inherits production's port, and a port-based search would let
# `stop 2` send a SIGTERM to production.
live_pid() {
  local p
  p=$(cat "$PIDF" 2>/dev/null || true)
  if [ -n "$p" ] && kill -0 "$p" 2>/dev/null \
     && tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -qE -- "--gpus $CARDS( |$)"; then
    echo "$p"; return 0
  fi
  p=$(pgrep -f -- "serve.*--gpus $CARDS( |$)" 2>/dev/null | head -1)
  [ -n "$p" ] && { echo "$p"; return 0; }
  return 1
}

stop() {
  stop_guard
  local pid="" AP=""
  if pid=$(live_pid); then
    AP=$(tr "\0" "\n" < /proc/$pid/cmdline 2>/dev/null | awk "/^--port\$/{getline; print}")
  fi
  # The collector watches one engine, so it goes down with it: a page pointed at a dead engine
  # is the 502 we shipped on 2026-12-12. LEGION_PANEL=0 leaves it running (a wave that wants the
  # NVML poller off the CPUs entirely sets it).
  #
  # But it is the PRODUCTION page, and start() only brings it up for port 8090, so only the lane
  # that owns that port may take it down. A dev/bench boot on another port used to kill it here
  # unconditionally and never restore it (#60.15: the 2-card tier-TQ smoke blinded :8090 twice on
  # 2026-12-13, and /monitoring served 502 to the user until someone ran legion-panel.sh up by
  # hand). Guessing was the bug: with one collector for the box, "I have no live engine, so clear
  # the orphan" killed whichever page existed - a stopped lane-2 boot took the production page down
  # with it (#60.24, 14:20 the same day, one occurrence later), and the same trap re-arms for any
  # lane whose env inherits another lane's port. So name the engine when there is one, and when there
  # is not, sweep only collectors whose engine is gone. A page with a live engine behind it cannot be
  # reached from a lane that does not own it.
  if [ "${LEGION_PANEL:-auto}" != 0 ]; then
    bash /data/work/legion/legion-panel.sh down ${AP:+"$AP"} >/dev/null 2>&1 || true
  fi
  if [ -n "$pid" ]; then
    # Boot-archive discipline (2026-12-10): every stop of the PRODUCTION engine (port 8090)
    # freezes argv + lane.env + bootfacts + the raw log before the kill, so any later rate
    # question can be answered against the boot that produced it.
    if [ "$AP" = "8090" ]; then
      PARCHIVE_PID=$pid bash /data/work/legion/eval/parchive.sh "lane4-autostop-$(date +%Y%m%dT%H%M%S)" "${LEGION_LANE_ENV:-/data/work/legion/lane.env}" 8090 >/dev/null 2>&1 \
        && echo "stop: boot archived"
    fi
    echo "stop: TERM $pid"
    kill "$pid"; for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && { echo "stop: KILL $pid"; kill -9 "$pid"; }
  fi
  rm -f "$PIDF"
}

wait_health() {
  for _ in $(seq 1 "$HEALTH_TIMEOUT"); do
    if curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"'; then return 0; fi
    ! live_pid >/dev/null && { echo "start: process died"; return 1; }
    sleep 1
  done; return 1
}

# The boot's `busy` check sees the cards once, before the engine claims them.  It cannot see
# what actually ended the 21:44 boot of 2026-11-30: a second thread started a six-GPU server
# beside a running lane, the lane's free VRAM collapsed, its step buffers went entirely to
# host memory, and the process took a SIGSEGV - and nothing said so until a human asked.
#
# So the lane watches its own claim.  Two consecutive samples, because nvidia-smi answers
# empty sometimes: either our pid is gone, or a pid that is not ours holds memory on a card
# we were started on.  Both are written to the boot log (so the archive carries the cause of
# the death it shows) and to $ALARMS (so a wave can check one line for the whole night).
guard() {
  local mine uuids prev=0 log
  log=${LEGION_GUARD_LOG:-$(ls -t "$LOGD"/legion-"$CARDS"-*.log 2>/dev/null | head -1)}
  uuids=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v w="$GPUS" \
    'BEGIN{n=split(w,a,",");for(i=1;i<n+1;i++)g[a[i]]=1} g[$1]{printf "%s ",$2}')
  # Not an exit: nvidia-smi answers empty sometimes, and a watchdog that quits on one bad sample
  # leaves production unwatched with no trace - which is what the 4-card boot of 2026-12-01 06:16
  # looks like (guard pid dead, no alarm, no OOM, guard-4.out untouched since the prior boot).
  while [ -z "$uuids" ]; do
    echo "guard: no UUIDs for $GPUS yet, retrying in ${GUARD_S}s"
    sleep "$GUARD_S"
    uuids=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v w="$GPUS" \
      'BEGIN{n=split(w,a,",");for(i=1;i<n+1;i++)g[a[i]]=1} g[$1]{printf "%s ",$2}')
  done
  while :; do
    sleep "$GUARD_S"
    # Heartbeat: `status` reports the age of this rather than trusting a pidfile, so a dead
    # watchdog is one line of output instead of a mystery spanning a shift.
    date -Is > "${PIDF}.beat" 2>/dev/null
    mine=$(cat "$PIDF" 2>/dev/null)
    [ -n "$mine" ] && kill -0 "$mine" 2>/dev/null || {
      alarm "engine pid ${mine:-unknown} is gone (log: ${log:-none})" "$log"; return 0; }
    # A foreign holder on our cards, with its command line: the alarm has to name the culprit.
    local intr
    intr=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader |
      awk -F', ' -v u="$uuids" -v m="$mine" 'BEGIN{n=split(u,a," ");for(i=1;i<n+1;i++)g[a[i]]=1}
        g[$1] && $2+0!=m+0 {printf "%s@%s ",$2,$3}')
    if [ -n "$intr" ]; then
      prev=$((prev+1))
      [ "$prev" -ge 2 ] || continue
      local who
      who=$(for p in $intr; do [ "${p%%@*}" = "$p" ] || ps -o cmd= -p "${p%%@*}" 2>/dev/null | cut -c1-90; done | head -2 | tr '\n' '|')
      alarm "FOREIGN HOLDER $intr cmd=${who:-?}" "$log"
      prev=0
    else
      prev=0
    fi
  done
}

alarm() {
  local line
  line="$(date -Is) LANE-ALARM cards=$CARDS pid=$(cat "$PIDF" 2>/dev/null) :: $1"
  echo "$line" >> "$ALARMS"
  # Once per kind, into the boot log, where the crash's own last lines sit above it.
  [ -n "${2:-}" ] && [ -w "$2" ] && echo "$line" >> "$2"
  echo "$line" >&2
}

stop_guard() {
  local gp
  gp=$(cat "${PIDF}.guard" 2>/dev/null)
  [ -n "$gp" ] && kill -0 "$gp" 2>/dev/null && { kill "$gp" 2>/dev/null; echo "stop: guard $gp"; }
  # A guard whose pidfile went away is still a process; stop it too, or it keeps alarming for a
  # lane that no longer exists.
  for gp in $(pgrep -f -- "legion-lane.sh $CARDS guard" 2>/dev/null); do
    [ "$gp" = "$$" ] && continue
    kill "$gp" 2>/dev/null && echo "stop: guard $gp (found by name)"
  done
  rm -f "${PIDF}.guard" "${PIDF}.beat"
}

start() {
  local g bus short node seen_nodes="" ok=1 mtotal pinnable
  for g in ${GPUS//,/ }; do
    bus=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader | awk -F', ' -v i="$g" '$1==i{print $2}')
    short=$(printf '%04x:%s' "0x${bus%%:*}" "${bus#*:}")
    node=$(cat "/sys/bus/pci/devices/${short,,}/numa_node" 2>/dev/null || echo '?')
    case " $seen_nodes " in *" $node "*) continue ;; esac
    seen_nodes="$seen_nodes $node"
    read -r mtotal pinnable < <(awk '
      /MemTotal:/ {t=$4} /MemFree:/ {f=$4} /Active\(file\):/ {af=$4} /Inactive\(file\):/ {i2=$4}
      /Mapped:/ {m=$4} /Dirty:/ {d=$4} /Writeback:/ {wb=$4}
      END { e=f+af+i2-m-d-wb; if (e<0) e=0; mg=(t/10>16777216)?t/10:16777216;
            printf "%d %d", t, (e>mg? e-mg : 0) }' "/sys/devices/system/node/node$node/meminfo" 2>/dev/null)
    echo "node$node (gpu$g): total=$(( mtotal / 1024 )) MiB pinnable=$(( pinnable / 1024 )) MiB"
  done

  echo "start: gpus=$GPUS ctx=$CTX kv=$KV_VRAM+$KV_HOST prefix=$PREFIX_STATES/$PREFIX_INTERVAL long=$LONG_BATCH groups=$CARDS/$PIPE_MIN_GROUP"
  if [ -z "${ARM// /}" ] && [ -z "${INHERITED_EXTRA// /}" ]; then
    echo "start: no arm delta (production shape verbatim)"
  else
    [ -n "${INHERITED_EXTRA// /}" ] && echo "start: arm(LEGION_EXTRA)=$INHERITED_EXTRA"
    [ -n "${ARM// /}" ] && echo "start: arm(LEGION_ARM)=$ARM"
  fi
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | awk -F', ' -v w="$GPUS" -v B="${LEGION_BUSY_MIB:-1024}" \
    'BEGIN{n=split(w,a,",");for(i=1;i<n+1;i++)g[a[i]]=1} $2+0>B+0 && g[$1] {printf "%s(%s MiB) ",$1,$2}')
  if [ -n "$busy" ]; then echo "start: REFUSED, cards busy: $busy"; return 2; fi
  FLAGS=(--pipeline-groups "$CARDS" --pipeline-min-group "$PIPE_MIN_GROUP"
         --prefix-cache-states "$PREFIX_STATES" --prefix-cache-interval "$PREFIX_INTERVAL"
         --long-batch-tokens "$LONG_BATCH" --long-pipeline-micro "$LONG_MICRO")
  # These base values used to sit on the literal serve line, where the last-wins dedupe below
  # cannot see them: an arm repeating --kv-host-tokens then collided with the lane's own copy and
  # clap killed the boot ("cannot be used multiple times", measured 2026-12-02 on the U arm).
  # Anything an arm may override has to go through ARGS so a later twin replaces it.
  FLAGS+=(--cache-type-k "$CACHE_K" --cache-type-v "$CACHE_V"
          --kv-cache-tokens "$KV_VRAM" --kv-host-tokens "$KV_HOST"
          --max-batch-tokens "$MAXB")
  [ -n "$LONG_ALONE" ] && FLAGS+=(--long-alone-tokens "$LONG_ALONE")
  [ -n "$SPEC_K" ] && FLAGS+=(--spec-k "$SPEC_K")
  [ "$USE_DRAFTER" = 1 ] && FLAGS+=(--spec "$SPEC_MODE" --spec-draft "$MODEL_DIR/$DRAFTER")
  # last-wins dedupe over the whole argv: an arm that repeats a base flag (or a lane env that
  # repeats its own) replaces it, instead of failing the boot on a duplicate argument.
  TAIL=("${FLAGS[@]}" $EXTRA)
  ARGS=()
  for (( __i=0; __i<${#TAIL[@]}; __i++ )); do
    __w="${TAIL[$__i]}"
    case "$__w" in
      --*)
        __dup=0
        for (( __j=__i+1; __j<${#TAIL[@]}; __j++ )); do
          if [ "${TAIL[$__j]}" = "$__w" ]; then __dup=1; break; fi
        done
        if [ "$__dup" = 1 ]; then
          echo "start: $__w superseded by its later twin"
          __k=$((__i+1))
          if [ "$__k" -lt ${#TAIL[@]} ] && [ "${TAIL[$__k]#--}" = "${TAIL[$__k]}" ]; then __i=$__k; fi
          continue
        fi
        ;;
    esac
    ARGS+=("$__w")
  done
  if [ -n "${LEGION_STRIP:-}" ]; then
    KEEP=(); __i=0
    while [ $__i -lt ${#ARGS[@]} ]; do
      __w="${ARGS[$__i]}"; __drop=0
      for __s in $LEGION_STRIP; do [ "$__w" = "$__s" ] && __drop=1 && break; done
      if [ "$__drop" = 1 ]; then
        echo "start: stripped $__w"
        __n=$((__i+1))
        if [ $__n -lt ${#ARGS[@]} ] && [ "${ARGS[$__n]#--}" = "${ARGS[$__n]}" ]; then __i=$__n; fi
      else
        KEEP+=("$__w")
      fi
      __i=$((__i+1))
    done
    ARGS=("${KEEP[@]}")
  fi
  # shellcheck disable=SC2086
  # Two lanes, one tier directory: the writer re-signs every entry it indexes with its own live
  # geometry, so a development boot pointed at production's tier quietly invalidates production's
  # revives (docs/ac922-production-shape.md). Nothing but an explicit opt-in may share a tier.
  TIERDIR=$(printf '%s' "$EXTRA" | sed -n 's/.*--conv-disk \([^ ]*\).*/\1/p')
  if [ -n "$TIERDIR" ] && [ "${LEGION_TIER_SHARE_OK:-0}" != 1 ]; then
    for other in 2 4 6; do
      [ "$other" = "$CARDS" ] && continue
      opid=$(pgrep -f -- "serve.*--gpus $other( |$)" 2>/dev/null | head -1)
      [ -n "$opid" ] || continue
      otier=$(tr '\0' ' ' < "/proc/$opid/cmdline" 2>/dev/null | sed -n 's/.*--conv-disk \([^ ]*\).*/\1/p')
      if [ "$otier" = "$TIERDIR" ]; then
        echo "start: REFUSED - the $other-card lane (pid $opid) already owns tier $TIERDIR;" >&2
        echo "       booting a second geometry here re-signs every entry. Give this lane its own" >&2
        echo "       --conv-disk, or set LEGION_TIER_SHARE_OK=1 if you mean it." >&2
        return 1
      fi
    done
  fi
  # /monitoring is a reverse proxy to the collector, and the collector listens one port per lane
  # (legion-panel.sh: 8077 for :8090, then the same offset above it as the engine). Say to this
  # engine where its own page is, or a second lane's proxy would read the first lane's numbers.
  setsid nohup env CUDA_VISIBLE_DEVICES=$GPUS LEGION_PANEL_PORT=$(bash /data/work/legion/legion-panel.sh port "$PORT" 2>/dev/null || echo 8077) "$BIN" serve \
    --model "$MODEL_DIR/$MODEL" \
    --host "$HOST_BIND" --port "$PORT" --device cuda --gpus "$CARDS" --experts cache \
    --max-seqs "$MAX_SEQS" --ctx-size "$CTX" --qsa-attn-chain --qsa-scores-tc --ple-ops \
    --weights-fp16 load --weights-fp16-gates --hc-fuse \
    --long-dataflow ${LEGION_PEERFLAG---long-dataflow-peer} \
    --expert-heat-pass-cap ${LEGION_HEAT_PASS_CAP:-1} \
    --model-name qwen3.8-flash-next --served-model-name qwen3.8-flash-next-test \
    "${ARGS[@]}" >> "$LOG" 2>&1 </dev/null &
  echo $! > "$PIDF"
  echo "start: pid $(cat "$PIDF") log $LOG bind=$HOST_BIND:$PORT"
  if wait_health; then echo "HEALTH-OK"; else echo "HEALTH-FAIL"; tail -40 "$LOG"; return 1; fi
  grep -aE "memory plan|KV pool sizing|host tier|expert slots|step budget|loaded in|listening" "$LOG" | tail -12
  if [ "$GUARD" = 1 ]; then
    setsid nohup env LEGION_GUARD_LOG="$LOG" "$SELF" "$CARDS" guard >> "$LOGD/guard-$CARDS.out" 2>&1 </dev/null &
    echo $! > "${PIDF}.guard"
    echo "guard: pid $(cat "${PIDF}.guard") every ${GUARD_S}s -> $ALARMS"
  fi
  # ...and comes back up with the production lane only. A bench boot on another port must not
  # repoint the page the user watches, so auto means port 8090; 1 forces it on, 0 keeps the
  # collector out of a measurement boot entirely.
  case "${LEGION_PANEL:-auto}" in
    0|off) : ;;
    1|on) bash /data/work/legion/legion-panel.sh up "$PORT" || echo "panel: not started - /monitoring will 502" ;;
    *) [ "$PORT" = 8090 ] && { bash /data/work/legion/legion-panel.sh up "$PORT" || echo "panel: not started - /monitoring will 502"; } || true ;;
  esac
}

status() {
  # Whether the watchdog is really watching: its process, and the age of its last sample. A pidfile
  # alone proved nothing, and the 4-card lane ran for hours with a dead guard and a clean status.
  local gpid gstate=off age gbad=0
  gpid=$(pgrep -f -- "legion-lane.sh $CARDS guard" 2>/dev/null | head -1)
  if [ "$GUARD" != 1 ]; then
    gstate=disabled
  elif [ -z "$gpid" ]; then
    gstate=DEAD
    gbad=1
  elif [ -f "${PIDF}.beat" ]; then
    age=$(( $(date +%s) - $(date -d "$(cat "${PIDF}.beat")" +%s 2>/dev/null || echo 0) ))
    if [ "$age" -le $(( GUARD_S * 4 )) ]; then gstate="alive ${age}s"; else gstate="STALLED ${age}s"; gbad=1; fi
  else
    gstate="started, no sample yet"
  fi
  local PID
  if PID=$(live_pid); then
    if [ "$(cat "$PIDF" 2>/dev/null)" = "$PID" ]; then
      echo "RUNNING pid $PID guard=$gstate"
    else
      echo "$PID" > "$PIDF"
      echo "RUNNING pid $PID guard=$gstate (pidfile missing or stale - recovered by --gpus match, and rewritten)"
    fi
    # Repair it rather than report it: an unwatched lane is the failure the guard exists to catch,
    # and the last thing anyone wants is to discover it while the lane is already down.
    if [ "$gbad" = 1 ]; then
      echo "status: guard was $gstate - restarting it on this boot"
      glog=$(ls -t "$LOGD"/legion-"$CARDS"-*.log 2>/dev/null | head -1)
      setsid nohup env LEGION_GUARD_LOG="$glog" "$SELF" "$CARDS" guard >> "$LOGD/guard-$CARDS.out" 2>&1 </dev/null &
      echo $! > "${PIDF}.guard"
      echo "guard: pid $! every ${GUARD_S}s -> $ALARMS"
    fi
    # `status 2` must not read the 4-card lane. PORT comes from lane.env, which carries production's
    # value, so a status call for the development lane printed the other lane's health and counters
    # and looked entirely plausible. The boot that is actually running already recorded its port.
    AP=$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | sed -n 's/.*--port \([0-9]*\).*/\1/p')
    if [ -n "$AP" ] && [ "$AP" != "$PORT" ]; then
        echo "port: $AP (lane.env says $PORT - reading the boot that is running)"
        PORT="$AP"
    fi
    # A bench boot is only clean if the claim is checkable, so status shows what the engine bound
    # rather than trusting the caller's environment (0.0.0.0 means strangers can reach the lane).
    AB=$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null | sed -n 's/.*--host \([^ ]*\).*/\1/p')
    [ -n "$AB" ] && echo "bind: $AB:${AP:-$PORT}"
    # Which tree is answering. lane.env names a path, and a path does not survive being reinstalled:
    # read the executable the kernel actually has mapped, then its stamp. A rate complaint is only
    # interpretable against the code that produced the rate (and "the fix is in" has to be checkable).
    # Not `readlink -f`: after `install` replaces the file of record the kernel reports
    # "/path/legion (deleted)", and -f resolves nothing at all - exactly the case worth showing.
    EXE=$(readlink "/proc/$PID/exe" 2>/dev/null | sed 's/ (deleted)$//')
    if [ -n "$EXE" ] && [ -r "$EXE.stamp" ]; then
        echo "binary: $(tr '\n' ' ' < "$EXE.stamp")"
    elif [ -n "$EXE" ]; then
        echo "binary: $EXE (no stamp)$(readlink "/proc/$PID/exe" 2>/dev/null | grep -q deleted && echo ' - replaced on disk since boot')"
    fi
    HJ=$(curl -s -m 5 "http://127.0.0.1:$PORT/health")
    echo "$HJ"
    # C1 (#457.1): the state cache spends host RAM to buy back a revive tax. A budget that nobody
    # reads is a leak with a name attached, and a cache that never hits is a free-looking change
    # that bought nothing - so status prints both the holding and the reuse rate, and a 0% reuse
    # on a lane with revives is visible without remembering to query /health.
    printf '%s' "$HJ" | python3 -c '
import json, sys
try:
    t = json.load(sys.stdin).get("conv_tier") or {}
except Exception:
    sys.exit(0)
if "state_cache_hit" in t:
    h = int(t.get("state_cache_hit", 0)); m = int(t.get("state_cache_miss", 0))
    pct = (100.0 * h / (h + m)) if h + m else 0.0
    print("c1: hit=%d miss=%d reuse=%.1f%% held=%.1f MiB"
          % (h, m, pct, int(t.get("state_cache_bytes", 0)) / 1048576.0))
# The blob mirror (--conv-blob-mirror-mib): same budget-nobody-reads rule as c1, and the two
# pools draw on the same host RAM, so the line ends with their sum - 
# that total is what the lane memory plan has to carry, not either pool alone.
if "blob_cache_hit" in t:
    h = int(t.get("blob_cache_hit", 0)); m = int(t.get("blob_cache_miss", 0))
    pct = (100.0 * h / (h + m)) if h + m else 0.0
    held = int(t.get("blob_cache_bytes", 0)) + int(t.get("state_cache_bytes", 0))
    print("cm: hit=%d miss=%d reuse=%.1f%% held=%.1f MiB mirror+c1=%.1f MiB"
          % (h, m, pct, int(t.get("blob_cache_bytes", 0)) / 1048576.0, held / 1048576.0))
' 2>/dev/null
    # Who else thinks it owns our cards, right now, and what the guard already saw.
    local uuids foreign
    uuids=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v w="$GPUS" \
      'BEGIN{n=split(w,a,",");for(i=1;i<n+1;i++)g[a[i]]=1} g[$1]{printf "%s ",$2}')
    foreign=$(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader |
      awk -F', ' -v u="$uuids" -v m="$PID" \
        'BEGIN{n=split(u,a," ");for(i=1;i<n+1;i++)g[a[i]]=1} g[$1] && $2+0!=m+0 {printf "%s(%s) ",$2,$3}')
    [ -n "$foreign" ] && echo "FOREIGN ON OUR CARDS: $foreign"
    [ -r "$ALARMS" ] && echo "alarms(last 3): $(tail -3 "$ALARMS" | tr '\n' ';')"
    # The admission shape and its traces, so a rate complaint can be read against the boot
    # that caused it (#418/#419): a queued row, a placement retried, a request refused.
    LOG=$(ls -t "$LOGD"/legion-"$CARDS"-*.log 2>/dev/null | head -1)
    if [ -n "$LOG" ]; then
      B=$(grep -m1 "resident window budget" "$LOG" | cut -c1-120)
      echo "log $LOG"
      echo "admission: ${B:-window budget off (rows enter regardless of size)}"
      # `pool wants` is a conv-tier block the boot refused to read because its geometry is not this
      # boot's (AC922 #435.8): three of them appeared only after the min-group/budget/kv_host change,
      # so an adopted shape silently re-prices how much of the disk tier is still readable.
      echo "since boot: revive=$(grep -c 'conv tier: hydrated' "$LOG") retry=$(grep -c 'retrying once' "$LOG") refused=$(grep -c 'admission refused' "$LOG") http400=$(grep -c ' 400 ' "$LOG") mism=$(grep -c 'pool wants' "$LOG")"
      # Live admission pressure: a window budget only means something if a queued row shows up.
      G=$(curl -s -m 5 -H "Authorization: Bearer ${LEGION_API_KEY:-}" \
            "http://127.0.0.1:$PORT/metrics" 2>/dev/null \
          | grep -E '^legion_engine_(running|decoding|prefilling|waiting|waiting_keys|kv_blocks_used) ' \
          | tr '\n' ' ')
      [ -n "$G" ] && echo "gauges: $G"
    fi
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
  else echo "DOWN"; fi
}

case "$ACTION" in
  start) start ;;
  stop) stop ;;
  restart) stop; sleep 5; start ;;
  status) status ;;
  guard) guard ;;
  *) echo "unknown action $ACTION" >&2; exit 2 ;;
esac
