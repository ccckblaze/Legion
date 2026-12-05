#!/bin/bash
# f14 - the real gate on a deep revive: the saved-state pool and the dump stride (AC922 S69.11).
#
# f11/f12 were built to answer "which binary writes the state sidecars", and f13's ud arm killed the
# question: an EMPTY tier, the patched binary, four full windows prefilled in one boot, and still
# `cached_tokens=0` at 249-291 s, with the engine's hydrate line printed ZERO times. So neither the
# 512 GiB cap nor the binary was the lever. Reading the writer instead shows two gates, both config:
#
#   src/engine/saved_states.rs:157 `store()` - a prompt save only exists, and only reaches the disk
#     (lm.rs:10361 -> 10381), if it lands a slot. Spaced saves get `slots.len()/2` of them at most
#     (line 170), so the lane's `--prefix-cache-states 24` gives **12 spaced slots** to a fixture that
#     wants four conversations' worth: the chains evict each other's deep states before any of them
#     is ever written.
#   --conv-disk-state-stride 8 (default, src/cli/serve.rs:1593) thins "32 states per full-window
#     conversation become 10", keeping the last four plus every 8th - so even the survivors sit
#     shallow. `HydrateTask::plan` (conv_tier.rs:1900) then looks for a state of the exact
#     `conv_state_size` in `(start, m]`, finds none, returns None, and the row prefills from zero.
#
# The arms, each on its OWN empty tier (a shared tier would let a later arm read an earlier arm's
# states and fake a hit):
#
#   a  the live production values (24 slots, stride 8, state cache 2 GiB)  - reproduce the miss
#   b  256 slots, stride 0, state cache 16 GiB  - 4 x 32 spaced states fit inside the 128-slot spaced
#      quota: proves the revive is reachable at all, and prices the RAM (28.3 GiB pinned states +
#      16 GiB cache, against node0's 90 GiB pinnable)
#   c  128 slots, stride 4, state cache 4 GiB   - the adoptable middle: 4 x (4 tail + every 4th) = 32
#      spaced states inside a 64-slot quota, 14.5 GiB pinned
#
# Read per arm, in order: `hydrate_lines` (the plan firing at all is the first fact), the warm ttft
# column (3-7 s = a state resume, 230+ s = a whole cold prefill), `RESULT cold=k/4` and its tg column
# (a bigger pinned pool must not cost decode), then states_new/blocks_new/du.
# b hits and a misses -> the deep-revive ticket is a config change, and c decides what it costs.
# b misses too        -> the gate is upstream of both (the state bytes never match `conv_state_size`),
#                        which is a code question for the wall-share branch, not a knob.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; PORT=${F14_PORT:-8097}
BIN=${F14_BIN:-/data/work/legion/bin-ws.new}
SUM=$OUT/summary-f14.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export LB_MODEL=qwen3.8-flash-next-test
armflags() { case $1 in
    a) echo "" ;;
    b) echo "--prefix-cache-states 256 --conv-disk-state-stride 0 --conv-state-cache-mib 16384" ;;
    c) echo "--prefix-cache-states 128 --conv-disk-state-stride 4 --conv-state-cache-mib 4096" ;;
    *) return 1 ;; esac; }
tiervar() { echo "/data/cache/conv-tier-f14$1"; }
newer() { find "$1/$2" -type f -newermt "@$3" 2>/dev/null | wc -l; }
say "f14 start port=$PORT bin=$(basename "$BIN") sha=$(sha256sum "$BIN" 2>/dev/null | cut -c1-8) cache=${FW_CALIB_CACHE:-/data/work/legion/f5/fw-calib.json}"
for arm in ${F14_ARMS:-a b c}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  tier=$(tiervar "$arm"); rm -rf "$tier"; mkdir -p "$tier/blocks" "$tier/states"
  say "== $arm tier=$tier flags=[$flags]"
  t0=$(date +%s)
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" --conv-disk "$tier" $flags > "$OUT/f14-$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/f14-$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(ls -t logs/legion-4-*.log | head -1); pid=$(pgrep -f "bin-.* serve" | head -1)
  tr '\0' ' ' < /proc/$pid/cmdline | grep -oE -- "--(prefix-cache-states|conv-disk-state-stride|conv-state-cache-mib|conv-disk)( [0-9a-z/._-]+)?" | tr '\n' ' ' | sed 's/^/   argv /' | tee -a "$SUM"; echo | tee -a "$SUM"
  grep -m1 -E "saved prefix-cache states|memory plan part=.host" "$lg" | cut -c1-185 | sed 's/^/   /' | tee -a "$SUM"
  timeout 2400 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/f14-$arm-fw" 2>&1
  say "  fullwindow rc=$?"
  grep -E "^calib .* CACHED|^warm|^RESULT|^FULLWINDOW|^TIER" "$OUT/f14-$arm-fw" | sed 's/^/   /' | tee -a "$SUM"
  say "  hydrate_lines=$(grep -ac 'conv tier: hydrate' "$lg") gate_expired=$(grep -ac 'hydrate gate expired' "$lg") hydrated=$(grep -ac 'conv tier: hydrated' "$lg")"
  say "  states_new=$(newer "$tier" states "$t0") blocks_new=$(newer "$tier" blocks "$t0") du=$(du -shL "$tier" 2>/dev/null | cut -f1) memfree=$(awk '/MemAvailable/{printf "%.1f GiB", $2/1048576}' /proc/meminfo)"
  grep -a "request done" "$lg" | sed -e 's/.*prompt_tokens=/ptok=/' -e 's/ cached_tokens=/ cached=/' -e 's/ completion_tokens.*//' | tail -4 | sed 's/^/   /' | tee -a "$SUM"
  cp "$lg" "$OUT/f14-$arm.log"; sleep 6
done
say "f14 done"
