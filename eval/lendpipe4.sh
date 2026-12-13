#!/bin/bash
# lendpipe4.sh - two readouts, one 4-card boot (docs/ac922-nvfp4-loop-ops.md #60.24, #63.9, #63.10).
#
#  W: the warm deep window.  Rounds form there already (chain 1 at 131K: batch=4 seqs=1 verify=false,
#     100 exits/s, round 10.2 ms = exec 9.36 + device 1.54 + host 0.03 us/step; the 262K legs run at
#     40 exits/s = 25 ms for only +24 % bytes), so the ticket is the round's composition.  Two
#     instruments, both already in the binary: the engine's phase clock
#     (RUST_LOG=legion::engine::lm::host_time=debug -> `host time per step`, us/step per 5 s window)
#     and the executor's per-round trace (`pipe round`: start_ms/stage_done_ms/exit_ms/total_ms).
#  S: the cold storm.  There the cache stays lent and #60.24 measured formed=0 in 208/208 samples.
#     Form A (LEGION_PIPE_ALLOW_LEND) lets the window form over a lent cache; the _FILE variant
#     switches it between storms inside one boot, which the +-15 % boot drift otherwise eats.
#
# Discipline (the lane's standing rules): quiet gate, stop the serving process rather than firewall
# it, bind 127.0.0.1 only, the arm's env goes through a COPY of lane.env (lane.env re-exports
# LEGION_BIN/PORT after the caller's environment, so exporting them is silently ignored - #63.5),
# every lane call releases the flock fd (9>&-), fresh conv-tier per chain, archive the boot, hand
# production back through eval/wprod.sh.
#
# env: L4_CARDS(4) L4_BIN L4_WIN(131072) L4_SWIN(=L4_WIN) L4_BANDS(2,4) L4_DTOK(400)
#      L4_ARMS("0 1 1 0") L4_STORMS(1) L4_N(4) L4_GEN(300) L4_SKIPW(0) L4_RESTORE(1)
#      L4_EXTRA (appended to the production argv) L4_FORCE(1 skips the quiet gate)
set -uo pipefail
SELF0=${BASH_SOURCE[0]}
cd /data/work/legion || exit 2
SRC=/data/work/legion-src-tier
CARDS=${L4_CARDS:-4}
WIN=${L4_WIN:-131072}
SWIN=${L4_SWIN:-$WIN}
DT=${L4_DTOK:-400}
BANDS=${L4_BANDS:-2,4}
STORMS=${L4_STORMS:-1}
ARMS=${L4_ARMS:-"0 1 1 0"}
N=${L4_N:-4}
GEN=${L4_GEN:-300}
RESTORE=${L4_RESTORE:-1}
QUIET_S=${L4_QUIET_S:-300}
TAGD=${L4_TAG:-lp}
OUT=f6/lendpipe4-$TAGD; mkdir -p $OUT
# Run from a private copy: bash reads a script as it executes, so editing this file while a chain
# is live makes it resume at a byte offset of the NEW text. That is what destroyed chain 1 on
# 12-14 03:5x - the storm leg never ran, the lane held the flock for 25 min, and a fragment of the
# tail stopped the engine with one request in flight. LP4_STABLE makes the re-exec happen once.
if [ "${LP4_STABLE:-0}" != 1 ]; then
  SELF=$(readlink -f "$SELF0") || exit 2
  cp "$SELF" "/tmp/lp4-run-$TAGD.sh" || exit 2
  exec env LP4_STABLE=1 bash "/tmp/lp4-run-$TAGD.sh" "$@"
fi
FLAG=${FLAG:-/tmp/lendpipe-allow-lend-$TAGD}
ENVF=/data/work/legion/lane-l4-$TAGD.env
LOGD=/data/work/legion/logs-l4
BIN=${L4_BIN:-/data/work/legion/bin-lendpipe.new}
mkdir -p "$LOGD"
export LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export LB_URL=http://127.0.0.1:8099 LB_MODEL=qwen3.8-flash-next-test
key(){ sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
export AGG_MODEL=qwen3.8-flash-next-test AGG_SEED=${L4_SEED:-20261214}
SUM=$OUT/bill.txt; : > "$SUM"
log(){ echo "L4 $(date +%H:%M:%S) $*" | tee -a "$SUM"; }
eng_pid(){ pgrep -f "^/data/work/legion/bin.* serve" | head -1; }
drain(){ local i b; for i in $(seq 1 30); do
  b=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2+0>1024 && ($1==0||$1==1||$1==3||$1==4) {c++} END{print c+0}')
  [ "${b:-1}" = 0 ] && return 0; sleep 5; done; log "WARN $b card(s) still busy"; }
wait_idle(){  # never stop the serving process with a request in flight: the stream is cut, and the
  # truncated answer looks like an engine fault to whoever is using it
  local i f; for i in $(seq 1 "${L4_IDLE_S:-120}"); do
    f=$(curl -s -m 5 -H "Authorization: Bearer $(key)" http://127.0.0.1:8090/metrics \
        | awk '/^legion_requests_in_flight /{print $2}')
    [ "${f:-1}" = 0 ] && return 0; sleep 1
  done; return 1; }
restore(){
  rc=$?; trap - EXIT
  bash legion-lane.sh "$CARDS" stop >/dev/null 2>&1; drain
  rm -f "$FLAG" "$ENVF"
  [ "$RESTORE" = 1 ] || { log "exit rc=$rc WITHOUT restoring"; return; }
  unset LEGION_PORT LEGION_HOST_BIND LB_URL LB_API_KEY
  bash eval/wprod.sh restore > "$OUT/reprod.log" 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok \
    && { bash eval/parchive.sh "l4-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1 | tee -a "$SUM"; log "production back"; } \
    || log "PRODUCTION DOWN - $OUT/reprod.log"
}
trap restore EXIT

# --- quiet gate ---------------------------------------------------------------------------------
if [ "${L4_FORCE:-0}" != 1 ] && [ -n "$(eng_pid)" ]; then
  k=$(key); s1=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
      | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
  sleep "$QUIET_S"
  s2=$(curl -s -m 5 -H "Authorization: Bearer $k" http://127.0.0.1:8090/metrics \
      | awk '/^legion_requests_in_flight /{a=$2} /^legion_engine_running /{b=$2} /^legion_engine_waiting /{c=$2} /^legion_completion_tokens_total /{d=$2} END{printf "%s %s %s %s",a,b,c,d}')
  { [ "$s1" = "$s2" ] && [ "${s1%% *}" = 0 ]; } || { log "ABORT: engine busy ($s1 -> $s2)"; exit 5; }
  log "quiet gate passed"
fi
exec 9>/tmp/legion-lane.lock; flock -n 9 || { log "ABORT: lane lock held"; exit 7; }

[ -x "$BIN" ] || { log "ABORT: no binary $BIN"; exit 3; }
if pgrep -f "[b]in-[a-z0-9.-]* serve" >/dev/null; then
  bash eval/wprod.sh snapshot > "$OUT/cut.txt" 2>&1
fi
grep -qx "export WPROD_BIN=/data/work/legion/bin-coinit" /data/work/legion/prod-state.sh \
  || { log "ABORT: restore target is not bin-coinit"; exit 6; }
wait_idle || { log "ABORT: production still busy, cards not taken"; exit 5; }
./legion-lane.sh "$CARDS" stop >> "$OUT/cut.txt" 2>&1 9>&-; sleep 6
[ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)" = "000" ] \
  || log "WARN: 8090 still answers"
log "cards taken; bin=$(basename $BIN)"

# --- the arm's lane.env copy: port, bind, binary, full round sampling ----------------------------
grep -v "^export LEGION_PORT=\|^export LEGION_HOST_BIND=\|^export LEGION_BIN=\|^export LEGION_DEBUG_STEP_TIMING=" lane.env > "$ENVF"
{ echo "export LEGION_PORT=8099"; echo "export LEGION_HOST_BIND=127.0.0.1"; echo "export LEGION_BIN=$BIN"
  # TIMING=1 samples every 8th exiting round, which with 4 groups aliases onto the SAME group
  # (chain 1's C6 legs: 109/109 rows with seqs=2). 3 = every round.
  echo "export LEGION_DEBUG_STEP_TIMING=3"; } >> "$ENVF"
echo 0 > "$FLAG"
TIER=/data/cache/conv-tier-l4-$TAGD
rm -rf "$TIER"; mkdir -p "$TIER"
RAW=${L4_RAW:-f6/prod.argv.raw}
BASE=$(python3.11 eval/prodbase.py "$RAW") || { log "ABORT: prodbase ($RAW)"; exit 4; }
log "base argv: $RAW ($(printf %s "$BASE" | wc -w) words)"
# L4_SED rewrites production's argv for a config A/B (eg 's/--spec-max-batch 16/--spec-max-batch 4/').
# The edit lands in the bill, so an arm's argv is on the record rather than implied by the flag name.
if [ -n "${L4_SED:-}" ]; then
  NEW=$(printf %s "$BASE" | sed -E "$L4_SED")
  [ "$NEW" != "$BASE" ] || { log "ABORT: L4_SED changed nothing"; exit 4; }
  dif=$(diff <(printf '%s\n' $BASE) <(printf '%s\n' $NEW) | grep -E "^[<>]" | tr '\n' ' ')
  BASE=$NEW; log "argv sed: $dif"
fi
log "argv tail: $(printf %s "$BASE" | tr ' ' '\n' | paste -sd' ' | tail -c 120)"
RUST_LOG="info,legion::model::core::exec::pipe=trace,legion::engine::lm::host_time=debug" \
LEGION_PIPE_ALLOW_LEND_FILE="$FLAG" LEGION_LOGD="$LOGD" \
LEGION_ARM="$BASE --conv-disk $TIER ${L4_EXTRA:-}" LEGION_LANE_ENV="$ENVF" \
  ./legion-lane.sh "$CARDS" restart > "$OUT/boot.log" 2>&1 9>&- \
  || { log "BOOTFAIL"; tail -20 "$OUT/boot.log" | tee -a "$SUM"; exit 5; }
curl -s -m 5 "$LB_URL/health" | grep -q ok || { log "NOHEALTH"; tail -30 "$OUT/boot.log" | tee -a "$SUM"; exit 6; }
LOG=$(ls -t "$LOGD"/legion-$CARDS-*.log | head -1)
POS=$(wc -l < "$LOG")
grep -qaE "expert slots|memory plan part=" "$LOG" || true
log "boot up: $LOG"
grep -aE "memory plan part=.CUDA0|expert slots|host tier" "$LOG" | tail -3 | sed 's/^/L4   /' | tee -a "$SUM"

# --- W: the warm band, traced -------------------------------------------------------------------
if [ "${L4_SKIPW:-0}" != 1 ]; then
  for rep in 1 2; do
    echo 0 > "$FLAG"; sleep 1
    AGG_URL="$LB_URL" AGG_OUT="$OUT/agg.jsonl" AGG_BANDS="$BANDS" \
      python3.11 -u $SRC/eval/aggarm8.py "l4-$TAGD-w$rep" "$WIN" "$DT" >> "$SUM" 2>&1 || log "w$rep agg ERR"
    log "warm rep$rep done"
  done
  log "trace rounds=$(grep -ac 'pipe round' "$LOG") clock=$(grep -ac 'host time per step' "$LOG")"
fi

# --- S: storms with the flag switched inside the boot -------------------------------------------
for a in $ARMS; do for s in $(seq 1 "$STORMS"); do
  echo "$a" > "$FLAG"; sleep 1
  tag="s$a-$(date +%H%M%S)"
  log "storm $tag flag=$a win=$SWIN n=$N"
  CS_SEED=$(date +%s) S93_N=$N S93_GEN=$GEN AB_TIMEOUT=3600 \
    python3.11 -u $SRC/eval/s93storm.py "l4-$TAGD-$tag" "$SWIN" > "$OUT/$tag.json" 2> "$OUT/$tag.err"
  python3.11 - "$OUT" "$tag" >> "$SUM" 2>&1 <<'PY' || true
import json,sys
out,tag=sys.argv[1:3]
d=json.load(open(f"{out}/{tag}.json")); st=d["storm"]
dur=[round(min([p["tg"] for p in r["probes"] if p.get("tg")] or [0.0]),1) for r in d["during"][:4]]
print(f"L4   storm {tag}: wall={st['wall']:.0f}s agg={st['agg']:.1f} errs={st['errs']} during_min_tg={dur}")
PY
done; done
bash eval/parchive.sh "l4-$TAGD-$(date +%Y%m%d-%H%M)" "$ENVF" 8099 > "$OUT/archive.txt" 2>&1 || true
log "chain done (archived: $(cat $OUT/archive.txt 2>/dev/null | tail -1))"
