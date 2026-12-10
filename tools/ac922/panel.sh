#!/bin/bash
# AC922 Legion perf panel control. Usage: panel.sh start|stop|status|restart
DIR="$(cd "$(dirname "$0")" && pwd)"
LANE_ENV="${LANE_ENV:-/data/work/legion/lane.env}"
PIDF="$DIR/panel.pid"; LOGF="$DIR/panel.out"
PORT="${PANEL_PORT:-8077}"
# The box has 3.11 as its panel interpreter and a plain `python3` that is not the
# same build; `start` and `pids` must agree on one, or a restart leaves the old
# process up and the pidfile pointing at a stranger.
PY="${PANEL_PY:-}"
if [ -z "$PY" ]; then for c in python3.11 python3; do
    command -v "$c" >/dev/null 2>&1 && { PY="$c"; break; }; done; fi
key(){ grep -oE 'sk-lm-[A-Za-z0-9:_-]+' "$LANE_ENV" | head -1; }
# The pidfile is a convenience, not the truth: a panel started by hand leaves it
# pointing at a dead pid, and `start` then happily collides with the live one.
# Ask the kernel which python is actually running the file. Matching comm exactly
# was the bug: a panel started by an interpreter named python3.11 is invisible to
# it, so `status` said down while the port was served, and `start` stacked a second
# collector behind a failing bind.
pids(){ local p c; for p in $(pgrep -f perf_panel.py 2>/dev/null); do
    [ "$p" = "$$" ] && continue
    c=$(cat "/proc/$p/comm" 2>/dev/null)
    case "$c" in
      python|python2*|python3*) echo "$p";;
    esac
  done; }
start(){ local UP="$(pids)"
  if [ -n "$UP" ]; then echo "$UP" >"$PIDF"; echo "panel already up pid=$UP on :$PORT"; return 0; fi
  LB_API_KEY="$(key)" PANEL_PORT="$PORT" setsid nohup "$PY" "$DIR/perf_panel.py" >>"$LOGF" 2>&1 </dev/null &
  sleep 2; local NOW="$(pids)"
  [ -n "$NOW" ] && echo "$NOW" >"$PIDF"
  if curl -s -m 3 "http://127.0.0.1:$PORT/healthz" >/dev/null; then echo "panel up pid=${NOW:-?} on :$PORT"
  else echo "FAILED to start; tail:"; tail -5 "$LOGF"; return 1; fi; }
stop(){ local P="$(pids)"
  if [ -z "$P" ] && [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then P="$(cat "$PIDF")"; fi
  if [ -n "$P" ]; then kill $P; echo "panel stopped pid=$P"; else echo "panel not running"; fi
  rm -f "$PIDF"; }
status(){ local P="$(pids)"
  if [ -n "$P" ]; then echo "pid=$P $(curl -s -m 3 http://127.0.0.1:$PORT/healthz)"
  else echo "down (pidfile says: $(cat "$PIDF" 2>/dev/null || echo none))"; fi; }
case "$1" in
  start) start;; stop) stop;; status) status;;
  restart) stop; start;;
  *) echo "usage: $0 start|stop|status|restart"; exit 2;;
esac
