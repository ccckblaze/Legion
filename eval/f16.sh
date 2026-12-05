#!/bin/bash
# f16 - the read-back pipe, which S69.13 now says is the actual lever on a warm full-window revive.
#
# f14's baseline arm (production argv, empty tier) revived all four full windows: `cached_tokens=261632`
# on every chain and `hydrate_lines=34`. The miss was never the problem - the wall is. Warm ttft came
# back 139/215/252/252 s against a 249-291 s cold prefill, i.e. a ~35-50 % saving that degrades as the
# four chains queue behind one pipe. Two defaults define that pipe:
#
#   --conv-disk-hydrate-budget 256 (src/cli/serve.rs:1598): blocks uploaded per placement attempt. A
#     full window is 4088 blocks, so the revive is deliberately smeared over >= 16 engine steps -
#     D1's point was to never block the window, and the price is latency on the reviving row.
#   --conv-disk-verify-threads 8 (src/cli/serve.rs:1588): shared by every chain reviving at once,
#     which is exactly the 139 -> 252 s ordering above.
#
# Arms, all on the production argv, each on its own empty tier, paired against f14 arm a (24 slots,
# stride 8, budget 256, 8 threads, warm ttft 139.1/214.6/251.9/252.5, states_new 37):
#
#   h1   --conv-disk-hydrate-budget 1024   - 4x per attempt: ~4 steps instead of ~16
#   h2   --conv-disk-hydrate-budget 0      - the pre-D1 shape: the whole plan in one attempt (blocks
#        the window for it, so this arm reads as a trade, not a win: also record the boot's tg)
#   v16  --conv-disk-verify-threads 16     - the pool that the four chains are queueing behind
#
# Read per arm: the four warm ttft values (the fixture's own column), `hydrate_lines`/`hydrated`,
# `RESULT`'s tg and sum_tg (a revive that eats the decode windows is not a win), and the engine's
# `request done` cached= line. Accept only if the median warm ttft drops below f14-a's 233 s AND tg
# does not lose more than 5 % to f14-a.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; PORT=${F16_PORT:-8097}
BIN=${F16_BIN:-/data/work/legion/bin-ws.new}
SUM=$OUT/summary-f16.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export LB_MODEL=qwen3.8-flash-next-test
armflags() { case $1 in
    h1) echo "--conv-disk-hydrate-budget 1024" ;;
    h2) echo "--conv-disk-hydrate-budget 0" ;;
    v16) echo "--conv-disk-verify-threads 16" ;;
    *) return 1 ;; esac; }
tiervar() { echo "/data/cache/conv-tier-f16$1"; }
newer() { find "$1/$2" -type f -newermt "@$3" 2>/dev/null | wc -l; }
say "f16 start port=$PORT bin=$(basename "$BIN") control=f14a(ttft 139/215/252/252, hydrate_lines 34)"
for arm in ${F16_ARMS:-h1 h2 v16}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  tier=$(tiervar "$arm"); rm -rf "$tier"; mkdir -p "$tier/blocks" "$tier/states"
  say "== $arm tier=$tier flags=[$flags]"
  t0=$(date +%s)
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" --conv-disk "$tier" $flags > "$OUT/f16-$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/f16-$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(ls -t logs/legion-4-*.log | head -1)
  tr '\0' ' ' < /proc/$(pgrep -f "bin-.* serve" | head -1)/cmdline | grep -oE -- "--conv-disk-[a-z-]+ [0-9]+" | tr '\n' ' ' | sed 's/^/   argv /' | tee -a "$SUM"; echo | tee -a "$SUM"
  timeout 2400 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/f16-$arm-fw" 2>&1
  say "  fullwindow rc=$?"
  grep -E "^warm|^RESULT|^FULLWINDOW" "$OUT/f16-$arm-fw" | sed 's/^/   /' | tee -a "$SUM"
  say "  hydrate_lines=$(grep -ac 'conv tier: hydrate' "$lg") hydrated=$(grep -ac 'conv tier: hydrated' "$lg") gate_expired=$(grep -ac 'hydrate gate expired' "$lg") states_new=$(newer "$tier" states "$t0") blocks_new=$(newer "$tier" blocks "$t0")"
  grep -a "request done" "$lg" | sed -e 's/.*prompt_tokens=/ptok=/' -e 's/ cached_tokens=/ cached=/' -e 's/ completion_tokens.*//' | tail -4 | sed 's/^/   /' | tee -a "$SUM"
  cp "$lg" "$OUT/f16-$arm.log"; sleep 6
done
say "f16 done"
