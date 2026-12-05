#!/bin/bash
# f11 - the admission ceiling is the doctrine, so measure it as a curve, not as a setting.
#
# The lane's rule is "one full window per card": on 4 cards, 4 concurrent 262144-token windows, and
# the number the deliverable quotes is the per-row tg each of those 4 holds. The engine's own help
# says what happens when that ceiling is lifted: "the full-window four-way split collapsed to
# 1.5 tok/s a row when a third 262144 window entered beside two" - a window's rows share steps, and
# a step's size changes what a row advances, so the ceiling is a *rate* guarantee, not a capacity
# one. Production runs `--resident-window-budget 1310720` = five full windows, which is one more
# than the doctrine allows on 4 cards.
#
# Rows also ride beside prompts (S68: `prefilling` vetoes the pipelined window), so a 5th admitted
# window costs the 4 in-window rows more than the 5th earns. Whether that is true at this shape is
# what the arms read; the fixture is byte-exact (`fullwindow.py`, prompt + gen = 262144), which is
# also the deliverable's wording.
#
#   b5  production's budget (1310720) - the control, and the shape f9 just measured at n=2/n=4
#   b4  1048576: exactly 4 windows, the doctrine
#   b3  786432: three windows, so a 4th queues - the price of holding the rate
#   h2    production's budget + `--kv-host-tokens 2097152` (8 full windows of host KV)
#   h2cc  h2 + `--conversation-cache-mib 65536` (the RAM the chains need to be kept in)
# Each arm: n=4 (the deliverable), then n=5 (the over-subscription the ceiling is meant to refuse),
# and `--resident-window-starve` left at production's 600 s so a queue cannot hide a collapse.
# Non-bitwise through #49 (rows decoded together share steps), so a winner is gated, not adopted.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F11_PORT:-8097}
BIN=${F11_BIN:-/data/work/legion/bin-hgate}
SUM=$OUT/summary-f11.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export LB_MODEL=qwen3.8-flash-next-test
export AGG_URL="$LB_URL"; export AGG_MODEL="$LB_MODEL"
englog() { ls -t logs/legion-4-*.log 2>/dev/null | head -1; }
armflags() { case $1 in
    b5) echo "--resident-window-budget 1310720" ;;
    b4) echo "--resident-window-budget 1048576" ;;
    b3) echo "--resident-window-budget 786432" ;;
    # S69.2: the same wave reads capacity, not just admission. At n=4 the fixture's own `warm`
    # replays came back `cached_tokens=0` (187-196 s of cold prefill each), and the arithmetic says
    # why: `--kv-host-tokens 1179648` is 4.5 full windows, and four live windows are 4.0 of them,
    # so a chain that finished its prompt has nowhere to be kept for its next turn. Two arms buy
    # the room the doctrine needs (8 windows: four in flight, four parked for their next turn).
    h2) echo "--kv-host-tokens 2097152" ;;
    h2cc) echo "--kv-host-tokens 2097152 --conversation-cache-mib 65536" ;;
    *) return 1 ;; esac; }
say "f11 start port=$PORT bin=$BIN sha=$(cat ${BIN}.sha 2>/dev/null | cut -c1-8)"
for arm in ${F11_ARMS:-b5 b4}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  say "== $arm flags=[$flags]"
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(englog); say "  up log=$lg"
  grep -m1 -E "resident window" "$lg" | cut -c1-180 | sed 's/^/   /' | tee -a "$SUM"
  # A repeated occurrence of a clap flag takes the last value, but the boot line is the
  # only proof the arm really got its size: read it, and call the arm void if it does not.
  grep -m1 -E "KV cache: a host tier" "$lg" | cut -c1-150 | sed 's/^/   /' | tee -a "$SUM"
  grep -m1 -E "conversation cache|CC " "$lg" | cut -c1-150 | sed 's/^/   /' | tee -a "$SUM"
  for n in 4 5; do
    timeout 3600 python3.11 eval/fullwindow.py run --n $n --gen 512 --total 262144 > "$OUT/$arm-n$n" 2>&1
    say "  n=$n rc=$?"; grep -E "^(FULLWINDOW|calib|target)" "$OUT/$arm-n$n" | tail -3 | sed 's/^/   /' | tee -a "$SUM"
    python3.11 - "$OUT/$arm-n$n" <<'PY' 2>&1 | sed 's/^/   /' | tee -a "$SUM"
import json, sys
for line in open(sys.argv[1]):
    line = line.strip()
    if line.startswith("{"):
        d = json.loads(line)
        print("RESULT n=%s tg=%s sum=%.1f ttft=%s ctok=%s edge=%s/%s" % (
            d["n"], d.get("tg"), d.get("sum_tg") or 0.0, d.get("ttft"),
            d.get("ctok"), d.get("held_edge"), d["n"]))
PY
    sleep 10
  done
  timeout 1800 python3.11 eval/aggarm.py "f11-$arm" 131072 300 > "$OUT/$arm.agg" 2>&1
  say "  aggarm rc=$?"; grep -E "^f11-$arm C" "$OUT/$arm.agg" | sed "s/^/   /" | tee -a "$SUM"
  cp "$lg" "$OUT/$arm.log"
  python3.11 eval/deepprobe.py "$OUT/$arm.log" 200000 2>&1 | sed -n 1,14p | sed 's/^/   /' | tee -a "$SUM"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  sleep 8
done
if [ "${F11_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore-f11" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore-f11" 2>/dev/null || tail -3 "$OUT/restore-f11")"
fi
say "f11 done"
