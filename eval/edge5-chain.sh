#!/bin/bash
# edge5-chain: the five comparison items, one arm per boot, best-practice shape for every arm
# (chunk 8192 + FUSED=1/STAGE=1 on the NVFP4 arms + no-spec, since the loop arms can never
# carry --spec mtp: §15's matched-strip rule extended to the whole matrix).
#   A qfn-ud   @262144   - item 1 baseline
#   B qfn-nvf  @262144   - item 1 subject, item 2 baseline, item 3 baseline
#   C qfn-nvfl @262144   - item 2 subject
#   D q4-nvf   @262144   - item 3 subject, item 4 baseline
#   E q4-nvfl  @262144   - item 4 subject
#   F q4-nvfl  @1048576  - item 5 subject (the model's own full context)
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; SUM=$OUT/summary-edge5.txt
BIN=${E5_BIN:-/data/work/legion/bin-unstgfit}
PORT=8095
KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY}"')
say(){ echo "$(date +%H:%M:%S) E5 $*" | tee -a "$SUM"; }
export EDGE_URL="http://127.0.0.1:$PORT" EDGE_KEY="$KEY" EDGE_PORT="$PORT" EDGE_OUT=/data/work/legion/f5/edge5.json
export EDGE_MODEL=qwen3.8-flash-next-test LB_API_KEY="$KEY"

# production must be quiet before we take the lane
R5=$(bash eval/wprod.sh 2>/dev/null >/dev/null; awk -v c="$(date -u -d '-5 minutes' +%Y-%m-%dT%H:%M:%S)" '/request done/ && substr($0,1,19) >= c {n++} END{print n+0}' "$(ls -t logs/legion-4-*.log | head -1)")
say "prod req5m=$R5"
if [ "$R5" != 0 ] && [ "${E5_FORCE:-0}" != 1 ]; then say "ABORT: production took $R5 requests in the last 5 min (E5_FORCE=1 to override)"; exit 5; fi
bash eval/wprod.sh snapshot | tee -a "$SUM"

common=(--no-expert-cache-fill-prompt-room --max-batch-tokens 8192 --prefill-chunk 8192
        --resident-window-budget 1310720 --conv-disk-ttl-min 0 --conv-disk-gib 64)
# strip only the gate's own words; the expert profile is re-passed per-arm by EXTRAARR (each model
# has its own profile file), and --mtp-window/--spec-max-batch that survive from the promoted tail
# line are inert once --spec is gone (kind falls back to ngram).
strip='"--spec-draft --spec-depth-stop --mmproj --spec"'

armboot(){ # armboot <name> <model-dir> <model> <envs...>  ; extras stay in EXTRAARR
  local name=$1 mdir=$2 model=$3; shift 3
  rm -rf "/data/cache/edge5-$name"; mkdir -p "/data/cache/edge5-$name"
  # shellcheck disable=SC2086
  eval "bash eval/wprod.sh bench $BIN $PORT ENV:LEGION_MODEL_DIR=$mdir ENV:LEGION_MODEL=$model ENV:LEGION_STRIP=$strip ENV:LEGION_KV_HOST=1703936 $*" \
    --conv-disk "/data/cache/edge5-$name" "${common[@]}" "${EXTRAARR[@]:-}" > "$OUT/e5-$name.boot" 2>&1
  local rc=$?
  [ $rc -ne 0 ] && { say "$name BOOT-FAIL rc=$rc"; tail -3 "$OUT/e5-$name.boot" | sed "s/^/   /" | tee -a "$SUM"; return 1; }
  local lg; lg=$(ls -t logs/legion-4-*.log | head -1)
  say "$name up log=$lg fused=$(grep -ac 'fused' "$lg" 2>/dev/null) looped=$(grep -acm1 'looped core' "$lg" 2>/dev/null) geo=$(grep -ac 'GEOMETRY-PASS' "$lg" 2>/dev/null)"
}

measure(){ # measure <tag> <depth> <gen>
  local tag=$1 depth=$2 gen=$3
  say "$tag measuring edge@$depth"
  python3.11 eval/edge5.py "$tag" "$depth" "$gen" 2>&1 | tail -2 | tee -a "$SUM"
  grep -a "request done" "$(ls -t logs/legion-4-*.log | head -1)" | tail -2 \
    | grep -oE "prompt_tokens=[0-9]+ cached_tokens=[0-9]+ completion_tokens=[0-9]+ queue_ms=[0-9.]+|seconds=[0-9.]+ prefill_seconds=[0-9.]+ decode_tok_s=[0-9.]+" | tr "\n" " " | tee -a "$SUM"; echo | tee -a "$SUM"
}

handback(){ ./legion-lane.sh 4 stop >/dev/null 2>&1; sleep 8; bash eval/wprod.sh restore >> "$OUT/e5.restore" 2>&1; say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"; }
# NOTE: we keep the lane between arms and only restore at the very end (or on abort), so a dead
# arm cannot silently boot production mid-matrix (the 23:29 race lesson, S39).
steplane(){ ./legion-lane.sh 4 stop >/dev/null 2>&1; sleep 8; }

NVF="ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1 ENV:LEGION_LOOP_SHARE=true"
QFN=/data/models/LLM/legion-models
QDIR=qfn
UDM=Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf
NVM=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
LOOPQ=/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2

# ---------------- A: qfn UD ----------------
EXTRAARR=(--expert-profile /data/work/expert-profile-legion.bin)
armboot A-qfn-ud "$QFN" "$UDM" "" || { handback; exit 1; }
measure A 262144 256 || { handback; exit 1; }
steplane

# ---------------- B: qfn NVFP4 ----------------
EXTRAARR=(--expert-profile /data/work/expert-profile-legion.bin)
armboot B-qfn-nvf "$QFN" "$NVM" "ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1" && measure B 262144 256; steplane

# ---------------- C: qfn NVFP4 loop t2 ----------------
EXTRAARR=(--expert-profile /data/work/expert-profile-legion.bin --loop "$LOOPQ" --loop-depth 2)
armboot C-qfn-nvfl "$QFN" "$NVM" "ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1 ENV:LEGION_LOOP_SHARE=true" && measure C 262144 256; steplane

# ---------------- D: q4a3b NVFP4 (no loop) ----------------
Q4D=/data/models/LLM; Q4M=Qwen4-35B-A3B-NVFP4
EXTRAARR=(--expert-profile /data/work/expert-profile-q4a3b.bin --prefill-slots 2)
armboot D-q4-nvf "$Q4D" "$Q4M" "ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1 ENV:LEGION_CTX=262144" && measure D 262144 256; steplane

# ---------------- E: q4a3b NVFP4 loop t3 @262K ----------------
LOOP4=/data/models/LLM/Looped-Qwen4-35B-A3B/sushi/default_t3
EXTRAARR=(--expert-profile /data/work/expert-profile-q4a3b.bin --loop "$LOOP4" --loop-depth 3 --prefill-slots 2)
armboot E-q4-nvfl "$Q4D" "$Q4M" "ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1 ENV:LEGION_LOOP_SHARE=true ENV:LEGION_CTX=262144" && measure E 262144 256; steplane

# ---------------- F: q4a3b NVFP4 loop t3 @1M full context ----------------
EXTRAARR=(--expert-profile /data/work/expert-profile-q4a3b.bin --loop "$LOOP4" --loop-depth 3 --prefill-slots 2)
armboot F-q4-1m "$Q4D" "$Q4M" "ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1 ENV:LEGION_LOOP_SHARE=true ENV:LEGION_CTX=1048576" && measure F 1048576 256; steplane

say "MATRIX-DONE"
handback
