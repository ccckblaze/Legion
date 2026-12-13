#!/bin/bash
# wallmix.sh - price LEGION_DECODE_WALL_SHARE on the mixed shape inside one boot.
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
#      WM_BIN WM_FORCE=1
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=${WM_BIN:-bin-coinit}
OUT=${WM_OUTDIR:-f5/wallmix}
mkdir -p "$OUT"
export LEGION_LOGD=${LEGION_LOGD:-/data/work/legion/logs-a4}
mkdir -p "$LEGION_LOGD"
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" lane.env | head -1)
MID=${WM_MODEL:-qwen3.8-flash-next-test}
PORT=${WM_PORT:-8097}
SHARE_FILE=${WM_SHARE_FILE:-/tmp/legion-wshare}
SUM=$OUT/bill.txt
: > "$SUM"
say() { echo "$(date +%H:%M:%S) WM $*" | tee -a "$SUM"; }
r5() { bash -c 'cut=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
    awk -v c="$cut" "/request done/ && substr(\$0,1,19) >= c {n++} END{print n+0}" "$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)"'; }

[ "${WM_FORCE:-0}" = 1 ] || { say "prod req5m=$(r5)"; [ "$(r5)" != 0 ] && { say "ABORT: production is not quiet (WM_FORCE=1 to pass)"; exit 5; }; }

tag=wm1
envf=lane-wm-$tag.env
tier=/data/cache/conv-tier-wm-$tag
rm -rf "$tier"; mkdir -p "$tier"
echo 0 > "$SHARE_FILE"
grep -v '^export LEGION_PORT=\|^export LEGION_HOST_BIND=\|^export LEGION_BIN=\|^export LEGION_DECODE_WALL_SHARE=' lane.env > "$envf"
{ echo "export LEGION_PORT=$PORT"
  echo "export LEGION_HOST_BIND=127.0.0.1"
  echo "export LEGION_BIN=/data/work/legion/$BIN"
  echo "export LEGION_DECODE_WALL_SHARE=0"
  echo "export LEGION_DECODE_WALL_SHARE_FILE=$SHARE_FILE"; } >> "$envf"
say "boot $tag bin=$BIN port=$PORT share-file=$SHARE_FILE tier=$tier arms=${WM_ARMS:-0,90,0,90} box=${WM_BOX:-240}"
LEGION_ARM="--conv-disk $tier" LEGION_LANE_ENV=/data/work/legion/$envf $LANE 4 restart > "$OUT/$tag.boot" 2>&1
lg=$(ls -t "$LEGION_LOGD"/legion-4-*.log | head -1)
pos=$(wc -l < "$lg")
for _ in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' && break; sleep 5; done
curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' || { say "$tag NO-HEALTH"; exit 6; }
say "$tag up log=$(basename $lg)"

export WM_URL=http://127.0.0.1:$PORT WM_KEY=$KEY WM_MODEL=$MID WM_OUT=$OUT/rounds.json
export WM_SHARE_FILE=$SHARE_FILE WM_ARMS=${WM_ARMS:-0,90,0,90} WM_BOX=${WM_BOX:-240}
export WM_N_DEC=${WM_N_DEC:-2} WM_DEC_WIN=${WM_DEC_WIN:-65536}
export WM_N_COLD=${WM_N_COLD:-2} WM_COLD_WIN=${WM_COLD_WIN:-131072}
python3.11 -u eval/wallmix.py >> "$SUM" 2>&1 || say "fixture ERR"

curl -s -m 5 -H "Authorization: Bearer $KEY" http://127.0.0.1:$PORT/metrics \
  | grep -E "^legion_engine_(wall|running|waiting)" | tr '\n' ' ' > "$OUT/counters.txt"; echo >> "$OUT/counters.txt"
sed -n "$((pos+1)),\$p" "$lg" > "$OUT/$tag.seg.log"
grep -a "decode window formation\|expert cache lent\|conv tier: " "$OUT/$tag.seg.log" | tail -40 >> "$OUT/$tag.bill.txt"
P=$(pgrep -f "serve.*--port $PORT" | head -1)
[ -n "$P" ] && PARCHIVE_PID="$P" bash eval/parchive.sh "wm-$tag" "/data/work/legion/$envf" "$PORT" >> "$OUT/archive.txt" 2>&1
$LANE 4 stop >/dev/null 2>&1
sleep 8
# The handback inherits no LEGION_LOGD, so it resolves a different pidfile than the one this boot
# wrote; if the measured engine is still holding the cards, the restore would start a second one.
for _ in $(seq 1 24); do pgrep -f "bin-coinit serve" >/dev/null || break; sleep 5; done
pgrep -f "bin-coinit serve" >/dev/null && say "WARN: an engine is still running before the handback"
env -u LEGION_LOGD bash eval/wprod.sh restore >> "$OUT/restore" 2>&1
say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"
say DONE
