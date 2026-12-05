#!/bin/bash
# f16 - the one cell that decides production: bin-hgate on an EMPTY tier (AC922 S69.14).
#
# h15 (bin-hgate, full 513 GiB prod tier, production argv)      -> fire rows cached=0, revive failed
# f14-a/b (bin-ws.new, empty tier, production argv)              -> fire rows cached=261632, revive works
#
# Two variables moved at once, so neither "the production binary cannot save a revivable state" nor
# "the full tier / trim is what kills the revive" has been separated. That separation decides whether
# the lane needs a new binary (gates, adoption) or a tier-hygiene fix. One arm does it: bin-hgate on an
# empty tier, otherwise byte-for-byte f14-a's argv. (The old f16 - scanning --conv-disk-hydrate-budget -
# was cancelled by S69.14: measured upload is 3.9-4.2 GB/s, so the read-back was never the wall.)
#
# Read: the fire rows' cached_tokens/prefill_seconds/queue_ms, the `conv tier: hydrated` count, and
# the fixture's edge verdict. Revive works -> tier hygiene is the production bug. Revive fails ->
# the shipped binary is, and bin-ws.new has to go through the gates.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; PORT=${F16_PORT:-8097}
BIN=${F16_BIN:-/data/work/legion/bin-hgate}
TIER=/data/cache/conv-tier-f16h
SUM=$OUT/summary-f16.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export LB_MODEL=qwen3.8-flash-next-test
say "f16 start port=$PORT bin=$(basename "$BIN") sha=$(sha256sum "$BIN" 2>/dev/null | cut -c1-8) empty tier=$TIER (control: f14-a on bin-ws.new)"
rm -rf "$TIER"; mkdir -p "$TIER/blocks" "$TIER/states"
t0=$(date +%s)
if ! bash eval/wprod.sh bench "$BIN" "$PORT" --conv-disk "$TIER" > "$OUT/f16.boot" 2>&1; then
  say "BOOT-FAIL"; tail -10 "$OUT/f16.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 3; fi
lg=$(ls -t logs/legion-4-*.log | head -1); say "  up log=$(basename "$lg")"
tr '\0' ' ' < /proc/$(pgrep -f "bin-.* serve" | head -1)/cmdline | \
  grep -oE -- "--(prefix-cache-states|conv-disk-state-stride|conv-state-cache-mib|conv-disk|prefill-keep-cache|kv-host-tokens)( [0-9a-z/._-]+)?" | tr '\n' ' ' | sed 's/^/   argv /' | tee -a "$SUM"; echo | tee -a "$SUM"
timeout 2400 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/f16-fw" 2>&1
say "  fullwindow rc=$?"
grep -E "^warm|^RESULT|^FULLWINDOW|^TIER" "$OUT/f16-fw" | sed 's/^/   /' | tee -a "$SUM"
python3.11 - "$lg" <<'PY' | sed 's/^/   /' | tee -a "$SUM"
import re,sys
rows=[]
for l in open(sys.argv[1], errors="ignore"):
    if "request done" not in l: continue
    g=lambda k: (re.search(k+r"=([0-9.]+)", l) or [None,None])[1]
    if g("prompt_tokens")=="261636":
        rows.append((l[11:19], g("cached_tokens"), g("queue_ms"), g("prefill_seconds"), g("decode_tok_s")))
cold=[r for r in rows if r[1]=="0"]; warm=[r for r in rows if r[1] and r[1]!="0"]
print("phase split: warm-up(cold)=%d revive=%d" % (len(cold), len(warm)))
for r in warm: print("REWRITE t=%s cached=%s queue=%.0fms pf=%ss tg=%s" % (r[0], r[1], float(r[2]), r[3], (r[4] or "-")[:5]))
PY
say "  hydrated=$(grep -ac 'conv tier: hydrated blocks' "$lg") hydrate_lines=$(grep -ac 'conv tier: hydrate upload' "$lg") states_new=$(find $TIER/states -type f -newermt @$t0 | wc -l) blocks_new=$(find $TIER/blocks -type f -newermt @$t0 | wc -l)"
say "  VERDICT: $([ -n "$(grep -a 'REWRITE' "$SUM")" ] && echo 'bin-hgate CAN revive on an empty tier -> the full tier/trim is the production bug' || echo 'bin-hgate CANNOT revive -> the shipped binary is, and bin-ws.new must go through the gates')"
cp "$lg" "$OUT/f16.log"
