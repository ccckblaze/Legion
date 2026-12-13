#!/bin/bash
# tally4.sh - the residency heat-currency pair on the production 4-card shape
# (docs/ac922-nvfp4-loop-ops.md #63).  The arm here is a BINARY, not a flag: bin-tallycap is
# bin-coinit's tree (c8b7865) with one patch - the long steps' GPU tally takes the same
# --expert-heat-pass-cap the route-log path already honors, so a prompt step stops buying tens of
# heat for the one read of an expert it costs.  Why it is worth the lane: at the production shape
# (chunk 4096, sample 256, decay 0.95) one prompt step adds tens of heat to a hot expert against a
# decode step's 1, so the slots a deep window decodes with are the prompt's experts, and the
# crossover back needs ~ln(40)/ln(1/0.95) = 74 passes of every generation after it.
#
# Design (the night queue's lessons are load-bearing):
#  - Arms alternate (tally base base tally), so no arm owns the early or the late boot slot; the
#    patched arm goes first because its det gate is what says the patch is placement-only.
#  - det x3 per boot, read cross-arm: equal hashes = placement only; a mismatch invalidates the pair.
#  - Measured boots bind 127.0.0.1:8096, never 8090, and production is stopped for the window.
#  - Both factors of both phases are read: prefill (MB/token, GB/s) so the patch is not buying decode
#    with prompt speed, and decode (MB/token, tg) which is what the ticket is about.
#  - Archive every boot (eval/parchive.sh) and hand production back verbatim at the end.
#
# env: T4_ARMS (default "tally base base tally"), T4_BIN_<arm>, T4_FLAG_<arm>, T4_WIN, T4_DTOK,
#      T4_BANDS, T4_PORT, T4_FORCE=1 to skip the production-quiet gate.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
ARMS=${T4_ARMS:-"tally base base tally"}
OUT=${T4_OUT:-f5/tally4}; mkdir -p $OUT
export LEGION_LOGD=${LEGION_LOGD:-/data/work/legion/logs-t4}
mkdir -p "$LEGION_LOGD"
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" lane.env | head -1)
MID=qwen3.8-flash-next-test
PORT=${T4_PORT:-8096}
WIN=${T4_WIN:-262144}; DT=${T4_DTOK:-400}
export AGG_BANDS=${T4_BANDS:-2,4}
SUM=$OUT/bill.txt; AGG=$OUT/agg.jsonl; : > "$SUM"; : > "$AGG"
say(){ echo "$(date +%H:%M:%S) T4 $*" | tee -a "$SUM"; }
r5(){ bash -c 'cut=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
    awk -v c="$cut" "/request done/ && substr(\$0,1,19) >= c && /completion_tokens=1 / {next} /request done/ && substr(\$0,1,19) >= c {n++} END{print n+0}" "$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)"'; }

[ "${T4_FORCE:-0}" = 1 ] || { say "prod req5m=$(r5)"; [ "$(r5)" != 0 ] && { say "ABORT: production is not quiet (T4_FORCE=1 to pass)"; exit 5; }; }

exec 9>/tmp/legion-lane.lock
flock -n 9 || { say "ABORT: another measurement holds the lane lock"; exit 7; }

# Take the cards the way the box's discipline says: stop the serving process, do not firewall the
# port.  The arms then boot on 127.0.0.1:$PORT, which nothing already knows, and the snapshot is
# what `restore` comes back to.
say "cutting production (snapshot -> lane 4 stop)"
# Snapshot only while something really serves: with no process the snapshot falls back to
# PRODBIN_DEFAULT (bin-hgate, stale by weeks), and `restore` would then put that on 8090.
if pgrep -f "[b]in-[a-z0-9.-]* serve" >/dev/null; then
  env -u LEGION_LOGD -u LEGION_LANE_ENV bash eval/wprod.sh snapshot > "$OUT/cut.txt" 2>&1
else
  say "no serving process: keeping the existing snapshot" > "$OUT/cut.txt"
fi
grep -q "^export WPROD_BIN=/data/work/legion/bin-coinit$" /data/work/legion/prod-state.sh \
  || { say "ABORT: the restore target is not bin-coinit - fix /data/work/legion/prod-state.sh first"; exit 6; }
env -u LEGION_LOGD -u LEGION_LANE_ENV ./legion-lane.sh 4 stop >> "$OUT/cut.txt" 2>&1
sleep 8
code=$(curl -s -m 5 -o /dev/null -w "%{http_code}" http://127.0.0.1:8090/health)
[ "$code" = "000" ] || say "WARN: 8090 still answers ($code)"
grep -c "export WPROD_BIN=/data/work/legion/bin-coinit" /data/work/legion/prod-state.sh >/dev/null \
  || say "WARN: the snapshot is not bin-coinit - check $OUT/cut.txt"
say "production down, window open"

boot(){ local arm=$1 i=$2
  local tag="$arm$i" bin flags
  local dflt var bin flags
  case "$arm" in
    base) dflt=/data/work/legion/bin-coinit ;;
    tally) dflt=/data/work/legion/bin-tallycap ;;
    npl) dflt=/data/work/legion/bin-coinit ;;
    *) dflt=/data/work/legion/bin-$arm ;;
  esac
  var="T4_BIN_$arm";  bin=${!var:-$dflt}
  var="T4_FLAG_$arm"; flags=${!var:-}
  [ "$arm" = npl ] && flags=${flags:-"--no-prefill-learn"}
  [ -x "$bin" ] || { say "ABORT: no binary $bin for arm $arm"; return 1; }
  local envf=lane-t4-$tag.env tier=/data/cache/conv-tier-t4-$tag
  rm -rf "$tier"; mkdir -p "$tier"
  # Each leg seeds from its own copy of the production expert profile: a boot rewrites the file it
  # was given at shutdown (learned_profile from the raw routing counts, merged with what was there),
  # so legs that shared the production path would seed each other and production's next boot.
  local prof=/data/work/expert-profile-t4-$tag.bin
  cp -p /data/work/expert-profile-legion.bin "$prof"
  flags="$flags --expert-profile $prof"
  grep -v "^export LEGION_PORT=\|^export LEGION_HOST_BIND=\|^export LEGION_BIN=" lane.env > "$envf"
  { echo "export LEGION_PORT=$PORT"; echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_BIN=$bin"; } >> "$envf"
  say "boot $tag bin=$(basename $bin) [$flags] port=$PORT tier=$tier"
  LEGION_ARM="$flags --conv-disk $tier" LEGION_LANE_ENV=/data/work/legion/$envf $LANE 4 restart > "$OUT/$tag.boot" 2>&1 9>&-
  local lg; lg=$(ls -t "$LEGION_LOGD"/legion-4-*.log | head -1)
  local pos; pos=$(wc -l < "$lg")
  for _ in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' || { say "$tag NO-HEALTH"; return 1; }
  say "$tag up log=$(basename $lg)"
  export LB_URL=http://127.0.0.1:$PORT PROBE_BASE=http://127.0.0.1:$PORT LB_API_KEY=$KEY
  cd eval
  for k in 1 2 3; do timeout 900 python3.11 -u qualLegion.py det 2>&1 | tail -1 | sed "s/^/${tag}_DET$k /" >> ../$OUT/det.txt; done
  cd ..
  export AGG_URL=http://127.0.0.1:$PORT AGG_MODEL=$MID AGG_OUT="$AGG" AGG_SEED=20261213 AGG_HEADROOM=1200
  python3.11 eval/aggarm8.py "t4-$tag" "$WIN" "$DT" >> "$SUM" 2>&1 || say "$tag agg ERR"
  sed -n "$((pos+1)),\$p" "$lg" > "$OUT/$tag.seg.log"
  grep -a "decode window formation\|expert cache" "$OUT/$tag.seg.log" | tail -30 >> "$OUT/$tag.bill.txt"
  PARCHIVE_PID=$(pgrep -f "serve.*--port $PORT" | head -1) bash eval/parchive.sh "t4-$tag" "/data/work/legion/$envf" "$PORT" >> "$OUT/archive.txt" 2>&1
  say "$tag archived"
}

i=0; SEEN=""; MAP=""
for arm in $ARMS; do
  i=$((i+1)); tag="$arm$i"
  case " $SEEN " in *" $tag "*) say "ABORT: tag $tag not unique"; exit 8;; esac
  SEEN="$SEEN $tag"; MAP="$MAP $tag=$OUT/$tag.seg.log"
  boot "$arm" "$i" || say "$tag BOOT-FAIL"
  $LANE 4 stop >/dev/null 2>&1 9>&-; sleep 10
done

python3.11 eval/tallytab.py "$OUT" $MAP | tee -a "$SUM"
grep -h "det_same" $OUT/det.txt | sed "s/^/  /" >> "$SUM"

grep -q "^export WPROD_BIN=/data/work/legion/bin-coinit$" /data/work/legion/prod-state.sh \
  || say "WARN: handing back to $(cat /data/work/legion/prod-state.sh | tail -1), not bin-coinit"
env -u LEGION_LOGD bash eval/wprod.sh restore >> "$OUT/restore" 2>&1 9>&-
say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"
say DONE
