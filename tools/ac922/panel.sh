#!/bin/bash
# AC922 Legion perf panel control. Usage: panel.sh start|stop|status|restart
DIR="$(cd "$(dirname "$0")" && pwd)"
LANE_ENV="${LANE_ENV:-/data/work/legion/lane.env}"
PIDF="$DIR/panel.pid"; LOGF="$DIR/panel.out"
PORT="${PANEL_PORT:-8077}"
key(){ grep -oE 'sk-lm-[A-Za-z0-9:_-]+' "$LANE_ENV" | head -1; }
running(){ [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; }
start(){ if running; then echo "panel already up pid=$(cat $PIDF)"; return 0; fi
  LB_API_KEY="$(key)" PANEL_PORT="$PORT" setsid nohup python3 "$DIR/perf_panel.py" >>"$LOGF" 2>&1 & echo $! >"$PIDF"
  sleep 2; if curl -s -m 3 "http://127.0.0.1:$PORT/healthz" >/dev/null; then echo "panel up pid=$(cat $PIDF) on :$PORT"; else echo "FAILED to start; tail:"; tail -5 "$LOGF"; return 1; fi; }
stop(){ if running; then kill "$(cat "$PIDF")" && rm -f "$PIDF" && echo "panel stopped"; else echo "panel not running"; fi; }
status(){ if running; then echo "pid=$(cat $PIDF) $(curl -s -m 3 http://127.0.0.1:$PORT/healthz)"; else echo "down"; fi; }
case "$1" in
  start) start;; stop) stop;; status) status;;
  restart) stop; start;;
  *) echo "usage: $0 start|stop|status|restart"; exit 2;;
esac
