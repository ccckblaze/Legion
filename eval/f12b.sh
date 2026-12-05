#!/bin/bash
# f12b - bisect the same-boot deep revive across TWO axes at once (AC922 S69.10).
#
# f11's h15 arm falsified the capacity premise (7.0 host windows, every warm replay still
# cached_tokens=0), and the disk census names the second suspect: the production tier sits at
# 513.5 GiB against its 512 GiB cap - the boot itself says "29 foreign entries 3.2 GiB held to the
# cap" - and states/ took ZERO new entries across the whole h15 boot while blocks/ still wrote at
# 23:24. Two explanations survive and the old three-arm bisect could not separate them, because every
# arm read the same full tier:
#
#   a  bin-hgate   + the full production tier  - reproduce what the lane does today (expected: cold)
#   b  bin-hgate   + an empty tier             - the cap/trim hypothesis, same binary
#   c  bin-ws.new  + an empty tier             - the binary hypothesis, same clean tier
#
# (`--conv-disk` needs no strip: the lane dedupes last-wins, so the arm's twin replaces the base.)
#
# Read per arm: the warm ttft column (3-7 s = a state resume, 230+ s = a whole cold prefill),
# `RESULT cold=k/4`, states_new/blocks_new since the boot, hydrate_lines/gate_expired.
#   b hits, a misses  -> the 512 GiB cap is the lever: raise it or fix the trim order.
#   b misses, c hits  -> the binary is the lever: the lane serves a build that cannot save states.
#   both miss         -> the save predicate itself (lm.rs:6677 end_saves), a code question, not config.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; PORT=${F12_PORT:-8097}
PROD_TIER=${F12_PROD_TIER:-/data/cache/conv-tier-prod}
EMPTY_TIER=${F12_EMPTY_TIER:-/data/cache/conv-tier-f12e}
SUM=$OUT/summary-f12b.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export LB_MODEL=qwen3.8-flash-next-test
armbin() { case $1 in a|b) echo /data/work/legion/bin-hgate ;; c) echo /data/work/legion/bin-ws.new ;; *) return 1 ;; esac; }
armtier() { case $1 in a) echo "$PROD_TIER" ;; b|c) echo "$EMPTY_TIER" ;; *) return 1 ;; esac; }
newer() { find "$1/$2" -type f -newermt "@$3" 2>/dev/null | wc -l; }
say "f12b start port=$PORT prod=$PROD_TIER empty=$EMPTY_TIER cache=${FW_CALIB_CACHE:-/data/work/legion/f5/fw-calib.json}"
for arm in ${F12_ARMS:-a b c}; do
  bin=$(armbin "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  tier=$(armtier "$arm")
  if [ "$tier" = "$EMPTY_TIER" ]; then rm -rf "$EMPTY_TIER"; mkdir -p "$EMPTY_TIER/blocks" "$EMPTY_TIER/states"; fi
  say "== $arm bin=$(basename "$bin") sha=$(sha256sum "$bin" 2>/dev/null | cut -c1-8) tier=$tier"
  t0=$(date +%s)
  if ! bash eval/wprod.sh bench "$bin" "$PORT" --conv-disk "$tier" > "$OUT/f12b-$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/f12b-$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(ls -t logs/legion-4-*.log | head -1); say "  up log=$(basename "$lg")"
  tr '\0' ' ' < /proc/$(pgrep -f "bin-.* serve" | head -1)/cmdline | \
    grep -oE -- "--(conv-disk|kv-host-tokens|conv-state-cache-mib|prefix-cache-states|conv-disk-gib|conv-disk-hydrate-gate-ms)( [0-9a-z/._-]+)?" | tr '\n' ' ' | sed 's/^/   argv /' | tee -a "$SUM"; echo | tee -a "$SUM"
  grep -m1 "conv tier:" "$lg" | cut -c1-190 | sed 's/^/   /' | tee -a "$SUM"
  timeout 2400 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/f12b-$arm-n4" 2>&1
  say "  fullwindow rc=$?"
  grep -E "^calib .* CACHED|^warm|^RESULT|^FULLWINDOW|^TIER" "$OUT/f12b-$arm-n4" | sed 's/^/   /' | tee -a "$SUM"
  say "  states_new=$(newer "$tier" states "$t0") blocks_new=$(newer "$tier" blocks "$t0") du=$(du -shL "$tier" 2>/dev/null | cut -f1)"
  grep -a "request done" "$lg" | sed -e 's/.*prompt_tokens=/ptok=/' -e 's/ completion_tokens.*//' -e 's/ priority.*seconds=/ s=/' -e 's/ prefill.*//' | tail -5 | sed 's/^/   /' | tee -a "$SUM"
  say "  hydrate_lines=$(grep -ac 'conv tier: hydrate' "$lg") gate_expired=$(grep -ac 'hydrate gate expired' "$lg") tier_log=$(grep -ac 'conv tier:' "$lg")"
  cp "$lg" "$OUT/f12b-$arm.log"
  sleep 6
done
say "f12b done"
