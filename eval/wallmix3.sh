#!/bin/bash
# wallmix3.sh - the same mixed-shape box with a bounded grant (LEGION_DECODE_WALL_CAP_MS).
#
# Pass 2 prices the budget as production runs it: share from a file, no ceiling, so one grant claimed
# 71 s of a 7.9 s step's neighbourhood (budget = step_ms x share/(100-share), src/engine/lm.rs:12287)
# and the prefill byte rate fell 9.4x for a 20-30% credit gain. `decode_wall_cap_ms` is the knob that
# bounds it - `min(step_ms x share/(100-share), cap_ms x rows)` - but it is a OnceLock, so it is a
# property of the boot rather than of the round, and measuring it needs its own boot. Same shape,
# same fixture, same alternation.
#
# The wall budget grants decode-only rounds during prompt-bearing steps (src/engine/lm.rs:8668).
# Production runs share=90 with min_rows=1 and cold_min_tokens=16384, and the cold-storm ruler
# cannot see the mechanism at all because it never has prompt rows and decoding rows in the same
# step. This boots the lane with the share coming from a file, so the arms alternate inside one
# boot - the box drifts +-15 % boot to boot, and a two-boot pair cannot resolve a shape effect.
#
# Hygiene: the measured boot binds 127.0.0.1:8097, never 8090, so user traffic cannot enter a boot
# that is being measured; production is restored by eval/wprod.sh restore and /health is proven.
#
# env: WM_ARMS (default 0,90,0,90) WM_BOX WM_N_DEC WM_DEC_WIN WM_N_COLD WM_COLD_WIN WM_PORT
#      WM_TAG (fresh conv-tier/env per boot) WM_CAP_MS WM_SKIP_WARM
#      WM_BIN WM_FORCE=1
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=${WM_BIN:-bin-coinit}
# The 4-card lane is what this fixture was written for, but the mechanism it measures also has to be
# seen firing on the dev cards before a pass spends 20 minutes of production on it: WM_LANE=2 boots
# GPUs 2,5, keeps its own tier and port, and hands back nothing, because production never shared the
# cards. WM_ENV names the base lane env, WM_HANDBACK=1 restores the production lane at the end.
LANE_N=${WM_LANE:-4}
BASE_ENV=${WM_ENV:-lane.env}
HANDBACK=${WM_HANDBACK:-1}
OUT=${WM_OUTDIR:-f5/wallmix3}
mkdir -p "$OUT"
export LEGION_LOGD=${LEGION_LOGD:-/data/work/legion/logs-a4}
mkdir -p "$LEGION_LOGD"
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" "${WM_KEYFILE:-lane.env}" | head -1)
MID=${WM_MODEL:-qwen3.8-flash-next-test}
PORT=${WM_PORT:-8097}
SHARE_FILE=${WM_SHARE_FILE:-/tmp/legion-wshare}
# The wall-pipe arm of the same grant (docs #60.23): 0 buys the budget with whole steps, 1 with the
# decoding groups in flight. One file per round, so both arms share a boot, a tier and a corpus.
PIPE_FILE=${WM_PIPE_FILE:-/tmp/legion-wpipe}
SUM=$OUT/bill.txt
: > "$SUM"
say() { echo "$(date +%H:%M:%S) WM $*" | tee -a "$SUM"; }
r5() { bash -c 'cut=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
    awk -v c="$cut" "/request done/ && substr(\$0,1,19) >= c && /completion_tokens=1 / {next} /request done/ && substr(\$0,1,19) >= c {n++} END{print n+0}" "$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)"'; }

if [ "$LANE_N" = 4 ]; then
  [ "${WM_FORCE:-0}" = 1 ] || { say "prod req5m=$(r5)"; [ "$(r5)" != 0 ] && { say "ABORT: production is not quiet (WM_FORCE=1 to pass)"; exit 5; }; }
fi

# One measurement boot may own the cards at a time. `legion-lane.sh 4 restart` takes the cards from
# whatever is already up, and the older script then still runs its own handback, which takes them
# back again and kills the newer boot: pass 5 lost its fourth round exactly this way (docs §60.21).
# The lock lives on fd 9 for the whole script, so exit, error and kill all release it - but
# only if the children do not inherit it: the lane script daemonizes the engine, the guard
# and the panel under this shell, so every child that can outlive us is started with 9>&-.
exec 9>/tmp/legion-lane.lock
flock -n 9 || { say "ABORT: another measurement holds the lane lock"; exit 7; }

tag=${WM_TAG:-wm1}
envf=lane-wm-$tag.env
tier=/data/cache/conv-tier-wm-$tag
rm -rf "$tier"; mkdir -p "$tier"
echo 0 > "$SHARE_FILE"
echo 0 > "$PIPE_FILE"
grep -v '^export LEGION_PORT=\|^export LEGION_HOST_BIND=\|^export LEGION_BIN=\|^export LEGION_DECODE_WALL_SHARE=' "$BASE_ENV" > "$envf"
{ echo "export LEGION_PORT=$PORT"
  echo "export LEGION_HOST_BIND=127.0.0.1"
  echo "export LEGION_BIN=/data/work/legion/$BIN"
  echo "export LEGION_DECODE_WALL_SHARE=0"
  echo "export LEGION_DECODE_WALL_SHARE_FILE=$SHARE_FILE"
  echo "export LEGION_DECODE_WALL_PIPE=0"
  echo "export LEGION_DECODE_WALL_PIPE_FILE=$PIPE_FILE"
  echo "export LEGION_DECODE_WALL_CAP_MS=${WM_CAP_MS:-900}"; } >> "$envf"
say "boot $tag bin=$BIN port=$PORT share-file=$SHARE_FILE cap_ms=${WM_CAP_MS:-900} tier=$tier arms=${WM_ARMS:-0,90,0,90} pipes=${WM_PIPES:-none} box=${WM_BOX:-180}"
LEGION_ARM="--conv-disk $tier" LEGION_LANE_ENV=/data/work/legion/$envf $LANE "$LANE_N" restart > "$OUT/$tag.boot" 2>&1 9>&-
lg=$(ls -t "$LEGION_LOGD"/legion-$LANE_N-*.log | head -1)
pos=$(wc -l < "$lg")
for _ in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' && break; sleep 5; done
curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' || { say "$tag NO-HEALTH"; exit 6; }
say "$tag up log=$(basename $lg)"

export WM_URL=http://127.0.0.1:$PORT WM_KEY=$KEY WM_MODEL=$MID WM_OUT=$OUT/rounds.json
export WM_SHARE_FILE=$SHARE_FILE WM_ARMS=${WM_ARMS:-0,90,0,90} WM_BOX=${WM_BOX:-180}
export WM_PIPE_FILE=$PIPE_FILE
[ -n "${WM_PIPES:-}" ] && export WM_PIPES=$WM_PIPES
export WM_N_DEC=${WM_N_DEC:-2} WM_DEC_WIN=${WM_DEC_WIN:-65536}
export WM_N_COLD=${WM_N_COLD:-2} WM_COLD_WIN=${WM_COLD_WIN:-131072}
python3.11 -u eval/wallmix.py >> "$SUM" 2>&1 9>&- || say "fixture ERR"

curl -s -m 5 -H "Authorization: Bearer $KEY" http://127.0.0.1:$PORT/metrics \
  | grep -E "^legion_engine_(wall|running|waiting)" | tr '\n' ' ' > "$OUT/counters.txt"; echo >> "$OUT/counters.txt"
sed -n "$((pos+1)),\$p" "$lg" > "$OUT/$tag.seg.log"
grep -a "decode window formation\|expert cache lent\|conv tier: " "$OUT/$tag.seg.log" | tail -40 >> "$OUT/$tag.bill.txt"
P=$(pgrep -f "serve.*--port $PORT" | head -1)
[ -n "$P" ] && PARCHIVE_PID="$P" bash eval/parchive.sh "wm-$tag" "/data/work/legion/$envf" "$PORT" >> "$OUT/archive.txt" 2>&1
$LANE "$LANE_N" stop >/dev/null 2>&1 9>&-
if [ "$HANDBACK" = 1 ]; then
  sleep 8
  # The handback inherits no LEGION_LOGD, so it resolves a different pidfile than the one this boot
  # wrote; if the measured engine is still holding the cards, the restore would start a second one.
  for _ in $(seq 1 24); do pgrep -f "bin-coinit serve" >/dev/null || break; sleep 5; done
  pgrep -f "bin-coinit serve" >/dev/null && say "WARN: an engine is still running before the handback"
  env -u LEGION_LOGD bash eval/wprod.sh restore >> "$OUT/restore" 2>&1 9>&-
  say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"
fi
say DONE
