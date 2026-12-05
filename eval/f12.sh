#!/bin/bash
# f12 - the same-boot revive, bisected by binary (AC922 S69.9).
#
# f11's h15 arm falsified its own premise: with the host tier at 6 full windows (1572864 tokens,
# host_gib=31) all three warm replays of a chain that had been prefilled minutes earlier in the SAME
# boot came back `cached_tokens=0` at 236-253 s, i.e. a whole cold prefill. The 1179648 arm behaved
# the same way, so `--kv-host-tokens` is not the lever, and the capacity ticket closes as a non-cause.
#
# The disk census shows why a miss is inevitable when it happens: a hybrid model resumes a prefix only
# at a depth where a state sidecar exists, and `states/` took ZERO new entries during the h15 boot
# (the freshest were 22:41, from the previous wave's `big16k` boot on bin-instr.new), while `blocks/`
# deduped (the repeated filler yields the same block chains as earlier boots). No state entry -> no
# legal resume point -> full recompute, exactly what `cached_tokens=0` reports.
#
# So the question is which binary saves states at this shape. Dec-4's A1 calibration held four full
# windows with warm replays at 3.56-3.71 s on bin-hgate, so hgate could do it; the boots that wrote
# sidecars today ran bin-instr.new. Three arms, production's own argv (the lane default: 1179648 host
# tokens, budget 1310720), the same byte-exact fixture from the calibration cache, one boot each:
#
#   a  bin-hgate       production's binary      -> if this misses, the lane is serving a binary that
#                                                  cannot revive a deep chain
#   b  bin-instr.new   the 12-05 instrumented build, no instrumenting flags in the argv
#   c  bin-ws.new      tonight's build of the current tree (wall-share = main line + the patch)
#
# Read per arm: the `warm` ttft column (3-7 s = hit, 230+ s = cold), `cached_tokens` in the engine log,
# the count of NEW state files since the boot, and `RESULT ... cold=k/4`. Cost ~12 min per arm because
# the calibration cache removes the search.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F12_PORT:-8097}
SUM=$OUT/summary-f12.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
TIER=${F12_TIER:-/data/cache/conv-tier-prod}
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export LB_MODEL=qwen3.8-flash-next-test
armbin() { case $1 in
    a) echo /data/work/legion/bin-hgate ;;
    b) echo /data/work/legion/bin-instr.new ;;
    c) echo /data/work/legion/bin-ws.new ;;
    *) return 1 ;; esac; }
statecount() { # new state sidecars written since $1 (epoch seconds)
  find "$TIER/states" -type f -newermt "@$1" 2>/dev/null | wc -l; }
say "f12 start port=$PORT tier=$TIER cache=${FW_CALIB_CACHE:-/data/work/legion/f5/fw-calib.json}"
for arm in ${F12_ARMS:-a b c}; do
  bin=$(armbin "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  say "== $arm bin=$(basename "$bin") sha=$(sha256sum "$bin" 2>/dev/null | cut -c1-8)"
  t0=$(date +%s)
  if ! bash eval/wprod.sh bench "$bin" "$PORT" > "$OUT/f12-$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/f12-$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(ls -t logs/legion-4-*.log | head -1); say "  up log=$(basename "$lg")"
  tr '\0' ' ' < /proc/$(pgrep -f "bin-.* serve" | head -1)/cmdline | \
    grep -oE -- "--(kv-host-tokens|conv-state-cache-mib|prefix-cache-states|resident-window-budget) [0-9]+" | tr '\n' ' ' | sed 's/^/   argv /' | tee -a "$SUM"; echo | tee -a "$SUM"
  timeout 2400 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/f12-$arm-n4" 2>&1
  say "  fullwindow rc=$?"
  grep -E "^calib .* CACHED|^warm|^RESULT|^FULLWINDOW" "$OUT/f12-$arm-n4" | sed 's/^/   /' | tee -a "$SUM"
  say "  states_new=$(statecount "$t0")  blocks_new=$(find "$TIER/blocks" -type f -newermt "@$t0" 2>/dev/null | wc -l)"
  grep -a "request done" "$lg" | sed -e 's/.*prompt_tokens=/ptok=/' -e 's/ completion_tokens.*//' -e 's/ priority.*seconds=/ s=/' -e 's/ prefill.*//' | tail -6 | sed 's/^/   /' | tee -a "$SUM"
  say "  hydrate_lines=$(grep -ac 'conv tier: hydrate' "$lg") gate_expired=$(grep -ac 'hydrate gate expired' "$lg")"
  cp "$lg" "$OUT/f12-$arm.log"
  sleep 6
done
say "f12 done"
