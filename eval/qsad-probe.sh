#!/bin/bash
# qsad-probe.sh [BIN] [CARDS] [WINDOW] [GEN] - the cold-tier go/no-go measurement (AC922).
#
# What it decides. A tiered KV cache (refs/MFlashKV's premise) only pays if a decode step reads
# nearly the rows the step before it read: then the rows can live a tier down and arrive from a
# prefetch instead of a stall. If reuse is low, no I/O plumbing saves anything, so this is measured
# before anything is built. The threshold is the one set when the probe was commissioned:
# 90% of a step's selected pools
# already held by the previous step, at pool granularity (the indexer's own unit, `kpool` tokens).
#
# How it measures. `LEGION_DEBUG_QSA_DEC` makes the sparse-attention op write every small step's
# selection rows out (see `docs/debug-env.md`); `eval/qsa_reuse.py` rebuilds the steps from the
# records and reports the overlap. Nothing about the model's numbers changes: the rows are read off
# the device after the step that computed them, and the op already runs outside a graph capture while
# the switch is set.
#
# One deep stream, because the question is per-row reuse, not concurrency; above `--spec-depth-stop`
# the engine drafts nothing, so a step is one token a sequence and the records carry no draft rows.
set -uo pipefail
D=${LEGION_DIR:-/data/work/legion}
BIN=${1:-$D/bin-qsadec}
CARDS=${2:-2}
WINDOW=${3:-131072}
GEN=${4:-2200}
PORT=${QSAD_PORT:-8095}
TAG=qsad-$(date +%Y%m%d-%H%M%S)
OUT=$D/out/$TAG
mkdir -p "$OUT"
[ -x "$BIN" ] || { echo "no binary at $BIN - build it first" >&2; exit 1; }

LANEF=$D/lane.env.$TAG
BASE=${QSAD_BASE_ENV:-$D/lane-dev-adviz.env}
[ -r "$BASE" ] || { echo "cannot read $BASE" >&2; exit 1; }
{
  echo "# derived from $(basename "$BASE") for $TAG: the QSA decode-selection probe"
  cat "$BASE"
  echo "export LEGION_BIN=$BIN"
  echo "export LEGION_PORT=$PORT"
  echo "export LEGION_DEBUG_QSA_DEC=$OUT/qsa-dec.bin,limit=24000"
} >> "$LANEF"

cd "$D" || exit 1
echo "=== boot $TAG bin=$(basename "$BIN") cards=$CARDS window=$WINDOW gen=$GEN $(date -Is)" | tee "$OUT/notes.txt"
LEGION_LANE_ENV=$LANEF ./legion-lane.sh "$CARDS" start 2>&1 | tee "$OUT/start.txt"
grep -q HEALTH-OK "$OUT/start.txt" || { echo "BOOT-FAIL" | tee -a "$OUT/notes.txt"; exit 1; }
LOG=$(sed -n 's/^start: pid [0-9]* log \([^ ]*\).*/\1/p' "$OUT/start.txt" | head -1)
KEY=$(sed -n 's/^export LEGION_API_KEY="\{0,1\}\([^" ]*\)"\{0,1\}/\1/p' "$LANEF" | tail -1)

export LB_URL="http://127.0.0.1:$PORT" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test
export CS_IGNORE_EOS=1 AB_TIMEOUT=7200
echo "--- one deep stream, $GEN tokens" | tee -a "$OUT/notes.txt"
python3.11 eval/coldstorm.py "$WINDOW" 1 "$TAG" "$GEN" 2>&1 | tee -a "$OUT/arms.txt"

SIZE=$(stat -c %s "$OUT/qsa-dec.bin" 2>/dev/null || echo 0)
echo "record file: $SIZE bytes" | tee -a "$OUT/notes.txt"
LEGION_LANE_ENV=$LANEF ./legion-lane.sh "$CARDS" stop 2>&1 | tail -2 | tee -a "$OUT/notes.txt"
cp "$LOG" "$OUT/boot.log" 2>/dev/null
rm -f "$LANEF"

# 400 = the model's own kv_bytes_per_token (19200) over its 48 layers, so every MiB here is one
# layer's bytes; the x12 line is what a step costs.
python3.11 "$D/eval/qsa_reuse.py" "$OUT/qsa-dec.bin" --kpool "${QSAD_KPOOL:-4}" --block "${QSAD_BLOCK:-64}" \
  --bytes-per-token "${QSAD_BPT:-400}" --caps "${QSAD_CAPS:-512,2048,8192}" 2>&1 | tee "$OUT/reuse.txt"

# The verdict, so a boot that failed the premise cannot be read as a result.
V=$(awk '/^  pools /{f=1} f && /tier holding the last  1 step/ {print $NF; exit}' "$OUT/reuse.txt")
[ -n "$V" ] || V=0
awk -v v="$V" 'BEGIN { exit (v + 0 >= 90) ? 0 : 1 }' \
  && echo "PROBE-PASS pool reuse lag1 = $V (>= 90): the tier premise holds" | tee -a "$OUT/notes.txt" \
  || echo "PROBE-FAIL pool reuse lag1 = $V (< 90): cold tier on this path is dead" | tee -a "$OUT/notes.txt"
