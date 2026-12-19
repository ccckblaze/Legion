#!/bin/bash
# legion-panel.sh <up|down|status|port> [engine_port] - the monitoring collector, one per lane.
#
# The engine only reverse-proxies the panel (src/server/routes/monitoring.rs: /monitoring/*
# -> LEGION_PANEL_PORT, default 8077), so the page is exactly as alive as this collector: on
# 2026-12-12 production served /monitoring/healthz = 502 because the collector had been started
# by hand the day before and died with the boot it watched. A hand-started collector cannot
# survive a lane restart, and a lane restarts on every bump - so the lane starts it: start()
# brings it up against the engine it just booted (its port, log glob and conv-tier all read
# back from the live argv), stop() takes it down before the engine is archived.
#
# Why the engine's port is an argument now. One pidfile and one listener for the whole box cannot
# say "each lane watches its own engine", and every fallback that had to guess did damage: on
# 2026-12-13 14:20 a bench boot on the two dev cards ran `legion-lane.sh 2 stop` while no lane-2
# engine was live, so stop() could not read a port, read "unknown" as "the production lane", and
# killed the only collector there was - :8090 then answered /monitoring = 502 to the user until
# someone ran `legion-panel.sh up` by hand (docs/ac922-nvfp4-loop-ops.md #60.24, the second
# occurrence of the class behind #60.15). A collector is now keyed by the engine it watches: its
# own pidfile, its own port, and a `down` that can only ever find its own process.
LANE_ENV=${LEGION_LANE_ENV:-/data/work/legion/lane.env}
# shellcheck disable=SC1090
[ -r "$LANE_ENV" ] && . "$LANE_ENV"
set -uo pipefail
ROOT=/data/work/legion
LOGD=$ROOT/logs
ACT=${1:-up}
EPORT=${2:-${LEGION_PORT:-8090}}
# Whether the caller named an engine. `down` without one is the orphan sweep (see down()); every
# other action needs a lane, so it keeps the default above.
EPORT_ARG=${2:-}
PY=$(command -v python3.11 || command -v python3)
PIDF=$ROOT/panel-$EPORT.pid
# One listener per lane, derived rather than remembered: production (:8090) keeps the port the
# engine falls back to, every other lane gets the free one the same distance above its own.
# PANEL_PORT overrides the rule for a boot that wants a specific listener.
PPORT=${PANEL_PORT:-$((8077 + EPORT - 8090))}
# Production's page keeps the file every earlier note points at; a bench collector writes beside it.
PLOG=$LOGD/panel$([ "$EPORT" = 8090 ] && echo "" || echo "-$EPORT").log

engine_pid() {
    # This lane's engine and nothing else. The old loose match (`serve --model $ROOT`) is what let
    # one lane's `up` attach to another lane's engine.
    pgrep -f -- "serve.*--port $EPORT" 2>/dev/null | head -1
}

# Collectors watching THIS engine, by what they were started with rather than by a pidfile that may
# have been overwritten: `LB_URL` is the one thing that says which lane a poller belongs to.
mine() {
    local p
    for p in $(pgrep -f "perf_panel.py" 2>/dev/null); do
        [ -r "/proc/$p/environ" ] || continue
        if tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -qx "LB_URL=http://127.0.0.1:$EPORT"; then
            echo "$p"
        fi
    done
}

down() {
    # Two modes, and the difference is the whole bug. With a port, this is the lane taking its own
    # page down on its way out. Without one, the caller does not know which engine it had - which is
    # exactly the case that used to be answered by killing whatever collector existed - so only a
    # collector whose engine is really gone may be cleared, decided from that collector's own LB_URL.
    local p port gone=""
    for p in $(pgrep -f "perf_panel.py" 2>/dev/null); do
        [ -r "/proc/$p/environ" ] || continue
        port=$(tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | sed -n 's|^LB_URL=http://127.0.0.1:||p')
        if [ -n "$EPORT_ARG" ]; then
            [ "$port" = "$EPORT_ARG" ] || continue
        else
            pgrep -f -- "serve.*--port $port" >/dev/null 2>&1 && continue
            echo "panel: pid $p watches a dead :$port, clearing the orphan"
        fi
        kill "$p" 2>/dev/null
        for _ in $(seq 1 10); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
        kill -0 "$p" 2>/dev/null && kill -9 "$p" 2>/dev/null
        echo "panel: down ($p) watching :$port"
        gone=1
    done
    if [ "$gone" != 1 ]; then
        if [ -n "$EPORT_ARG" ]; then echo "panel: no collector watches :$EPORT_ARG"; else
            echo "panel: no collector is orphaned"; fi
    fi
    [ -n "$EPORT_ARG" ] && rm -f "$ROOT/panel-$EPORT_ARG.pid"
    return 0
}

up() {
    local pid argv PORT CARDS TIER GIB TTL KEY
    pid=$(engine_pid) || { echo "panel: no engine on :$EPORT to watch - start the lane first" >&2; return 1; }
    argv=$(tr "\0" " " < "/proc/$pid/cmdline" 2>/dev/null)
    PORT=$(printf '%s' "$argv" | sed -n 's/.*--port \([0-9]*\).*/\1/p')
    CARDS=$(printf '%s' "$argv" | sed -n 's/.*--gpus \([0-9]*\).*/\1/p')
    TIER=$(printf '%s' "$argv" | sed -n 's/.*--conv-disk \([^ ]*\).*/\1/p')
    GIB=$(printf '%s' "$argv" | sed -n 's/.*--conv-disk-gib \([0-9]*\).*/\1/p')
    TTL=$(printf '%s' "$argv" | sed -n 's/.*--conv-disk-ttl-min \([0-9]*\).*/\1/p')
    KEY=${LB_API_KEY:-${LEGION_API_KEY:-}}
    [ -n "$PORT" ] || { echo "panel: could not read --port from pid $pid" >&2; return 1; }
    down >/dev/null
    setsid nohup env LB_URL="http://127.0.0.1:$PORT" LB_API_KEY="$KEY" \
        LEGION_LOG_GLOB="$LOGD/legion-${CARDS:-6}-*.log" \
        CONV_TIER_DIR="$TIER" CONV_TIER_GIB="$GIB" CONV_TIER_TTL_MIN="$TTL" \
        PANEL_PORT="$PPORT" PANEL_BIND="${PANEL_BIND:-127.0.0.1}" \
        "$PY" -u "$ROOT/tools/ac922/perf_panel.py" >> "$PLOG" 2>&1 </dev/null &
    echo $! > "$PIDF"
    local i
    for i in $(seq 1 20); do
        curl -s -m 2 "http://127.0.0.1:$PPORT/healthz" | grep -q . && break
        sleep 1
    done
    curl -s -m 2 "http://127.0.0.1:$PPORT/healthz" | grep -q . \
        || { echo "panel: HEALTH-FAIL, see $PLOG" >&1; tail -20 "$PLOG" >&2; return 1; }
    echo "panel: pid $(cat "$PIDF") -> engine :$PORT (gpus=$CARDS, tier=${TIER:-none}, ${GIB:-?} GiB, ttl=${TTL:-?} min) on :$PPORT"
}

status() {
    local p
    p=$(cat "$PIDF" 2>/dev/null || true)
    [ -n "$p" ] || p=$(mine | head -1)
    if [ -n "$p" ] && kill -0 "$p" 2>/dev/null; then
        echo "panel: pid $p up (:$PPORT -> :$EPORT), $(curl -s -m 2 "http://127.0.0.1:$PPORT/healthz" | head -c 120)"
    else
        echo "panel: DOWN (:${PPORT} for engine :${EPORT} - the engine would proxy /monitoring to a dead collector)"
        return 1
    fi
}

case "$ACT" in
    up|start) up ;;
    down|stop) down ;;
    restart) up ;;
    status) status ;;
    port) echo "$PPORT" ;;
    *) echo "usage: $0 <up|down|status|port> [engine_port]" >&2; exit 2 ;;
esac
