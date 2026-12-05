#!/bin/bash
# q4smoke - boot Qwen4-35B-A3B-NVFP4 straight from its HF checkpoint (AC922 S69.18).
#
# The checkpoint is the qwen4 family under model_type `qwen4_moe`, which the loader now accepts
# (68a3fd9), and whose n-gram table is split over five safetensors files, which ple() now stacks
# in index order instead of demanding one back-to-back file. Everything else the mapper already
# read: ModelOpt NVFP4 per-expert rows (`moe` -> `stack_nvfp4`), the FP8 n-gram table with its one
# scale, the `mtp.*` head (`--spec mtp` with a directory model), and the tokenizer, which agrees
# with the released GGUF on every id (248,044 real + 276 pads) and on the chat template byte-for-byte.
#
# What this boot has to say for itself, in order:
#   the memory plan and `expert cache layers=40 slots=` - the pool is 18.1 GiB, so four cards can
#     hold ALL of it: hit_rate should sit near 1.0 with no streaming, which is a regime this box
#     has never run in;
#   GEOMETRY-PASS and a window at 262144 (the ctx the lane pins, far under the model's 1M);
#   det x3 and one 131K + one 262K stream for tg, against nothing yet - this wave is capability,
#     not a claim.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; PORT=${Q4_PORT:-8097}
BIN=${Q4_BIN:-/data/work/legion/bin-q4.new}
DIR=/data/models/LLM/Qwen4-35B-A3B-NVFP4
TIER=${Q4_TIER:-/data/cache/conv-tier-q4}
SUM=$OUT/summary-q4smoke.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c "source /data/work/legion/lane.env >/dev/null 2>&1; printf %s \"\${LEGION_API_KEY:-\${LB_API_KEY:-}}\"")
export LB_URL="http://127.0.0.1:$PORT"; export AGG_URL="$LB_URL"; export RT_LADDER=cross
export LB_MODEL=qwen3.8-flash-next-test; export AGG_MODEL=qwen3.8-flash-next-test
sha=$(sha256sum "$BIN" 2>/dev/null | cut -c1-8)
say "q4smoke start port=$PORT bin=$(basename "$BIN") sha=$sha dir=$DIR"
[ -x "$BIN" ] || { say "NO BINARY - build first (eval/build-q4.sh)"; exit 3; }
[ -f "$DIR/config.json" ] || { say "NO CHECKPOINT"; exit 3; }
./legion-lane.sh 4 stop > /dev/null 2>&1; sleep 6
n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
[ "$n" = 0 ] || { say "REFUSED, cards busy (apps=$n)"; exit 4; }
rm -rf "$TIER"; mkdir -p "$TIER/blocks" "$TIER/states"
# The lane base carries three flash-next-specific flags that must not ride on a q4 boot: its
# MTP draft file, its expert profile (trained on a different expert set) and its vision tower.
# LEGION_STRIP drops flag+value pairs from the argv before the engine sees them; without a draft
# path, --spec mtp reads the head from the checkpoint mtp.* tensors (lm.rs), which is the q4 path.
# LEGION_NVFP4_STAGE=0 is the f15 verdict (nvfp4_stage cache-lending starves the expert hit rate).
if ! bash eval/wprod.sh bench "$BIN" "$PORT" \
     ENV:LEGION_MODEL_DIR=/data/models/LLM ENV:LEGION_MODEL=Qwen4-35B-A3B-NVFP4 \
     "ENV:LEGION_STRIP=\"--spec-draft --expert-profile --mmproj\"" \
     ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=0 \
     --conv-disk "$TIER" \
     > "$OUT/q4smoke.boot" 2>&1; then
  say "BOOT-FAIL"; tail -20 "$OUT/q4smoke.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 5; fi
lg=$(ls -t logs/legion-4-*.log | head -1); say "  up log=$(basename "$lg")"
tr "\0" " " < /proc/$(pgrep -f "bin-.* serve" | head -1)/cmdline | grep -oE -- "--model [^ ]+" | sed "s/^/   /" | tee -a "$SUM"
for pat in "model: .*safetensors checkpoint" "expert cache layers" "memory plan part" "KV cache: a host tier" "GEOMETRY-PASS" "mtp" "hit_rate" "WARN |ERROR "; do
  c=$(grep -acE "$pat" "$lg" 2>/dev/null || true)
  grep -aE "$pat" "$lg" 2>/dev/null | tail -2 | cut -c1-190 | sed "s/^/   [$pat] /" | tee -a "$SUM"
  [ "$c" = 0 ] && say "   note: no line matching [$pat]"
done
python3.11 - "$lg" <<PY | sed 's/^/   /' | tee -a "$SUM"
import re,sys
t=open(sys.argv[1],errors="ignore").read()
for k in ["slots=(\\d+)","gib=([\\d.]+)","hit_rate=([\\d.]+)","pinnable=(\\d+)"]:
    print(k, sorted(set(re.findall(k,t)))[:6])
PY
say "  --- capability ---"
timeout 900 python3.11 det3r.py >> "$OUT/q4smoke.det" 2>&1; say "  det3 rc=$?"; tail -3 "$OUT/q4smoke.det" | sed 's/^/   /' | tee -a "$SUM"
timeout 1200 python3.11 eval/r5ktg.py > "$OUT/q4smoke.lad" 2>&1; say "  ladder rc=$?"; grep -E "^(s2k_x1|c8k|c20k|c33k|c64k|LADDER|AGG)" "$OUT/q4smoke.lad" | tail -8 | sed 's/^/   /' | tee -a "$SUM"
timeout 1800 python3.11 eval/fullwindow.py run --n 2 --gen 512 --total 262144 > "$OUT/q4smoke.fw" 2>&1; say "  fullwindow rc=$?"; grep -E "^warm|^RESULT|^FULLWINDOW" "$OUT/q4smoke.fw" | sed 's/^/   /' | tee -a "$SUM"
grep -aoE "hit_rate=[0-9.]+" "$lg" | sort -u | tail -3 | tr "\n" " " | sed 's/^/   final /' | tee -a "$SUM"; echo | tee -a "$SUM"
say "  err=$(grep -acE ' WARN | ERROR ' "$lg")"
./legion-lane.sh 4 stop > /dev/null 2>&1
say "q4smoke done"
