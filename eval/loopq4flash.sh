#!/bin/bash
# loopq4flash - the flash-next NVFP4 looped core on the production 4-card shape (§21's three arms).
#
#   bash eval/loopq4flash.sh loop     NVFP4 pack + `--loop default_t2` x2, no drafter
#   bash eval/loopq4flash.sh base     NVFP4 pack, no `--loop`, no drafter - the control that keeps
#                                     "what the loop costs" separate from "what NVFP4 costs"
#   bash eval/loopq4flash.sh prod     the UD pack with the lane's own `--spec mtp` (the reference)
#
# One arm per invocation, so a bad boot costs one boot. `wprod.sh bench` stops the serving process
# (it does not firewall it) and binds the arm to 127.0.0.1 on $LF_PORT, so a stray production
# request cannot enter the measurement and the measurement cannot touch production's text.
#
# steps (LF_STEPS, default "l0 det lad fw"):
#   l0     the self-describing lines, including `looped core: layers 48 -> 64 slots (2 x [16, 32)
#          passes 2)` - no line, no loop
#   needle the deep-window needle (eval/qualLegion.py needle) - L0's fourth item
#   det    det3r.py x3 (loop is not a bitwise claim, so this is "same prompt, same output", thrice)
#   lad    eval/r5ktg.py - tg by band plus the s8k_x4 / m33k_x2 aggregate rows
#   fw     eval/fullwindow.py run --n $LF_FW_N --total 262144 - the byte-exact full window
#   panel  LCB40 + GSM8K60 through /root/ac922-eval/eval_runner.py, dumps for tools/ac922/paircmp.py
#
# Why the loop arm's budgets shrink by 1/4: a slot is a whole layer, so T=2 adds the core's four
# full-attention layers to the window (12 -> 16) and 1.333x bytes per token. Holding the GiB and
# asking for the same token count would spend 33% more VRAM than production for the same window.
#
# Why both NVFP4 arms boot staged (2026-12-06, docs/ac922-q4-loop-adapter.md §23.5): with
# `LEGION_NVFP4_STAGE=0` the scaled stack's cold prefill ran 143-159 tok/s on two cards and
# `LEGION_NVFP4_FUSED=1` alone moved nothing (787 s -> 791 s at 130K). Staging plus its two
# prompt-step flags is what moved it: 10K cold 657.9 tok/s, 30K 941.8, det x3 unchanged. It costs
# device KV (272512 refused the boot, 196608 fits); the loop arm takes that 196608 for its own
# 1.333x bytes per token, so base keeps 262144 tokens and both arms ask for the same GiB. The
# staged shape is identical in the pair, which leaves `--loop` as the only difference between them.
set -uo pipefail
cd /data/work/legion || exit 2

ARM=${1:-loop}
OUT=${LF_OUT:-f5}
PORT=${LF_PORT:-8098}
CARDS=${LF_CARDS:-4}
STEPS=${LF_STEPS:-l0 needle det lad fw}
BIN=${LF_BIN:-/data/work/legion/bin-loopq4}
NVF=${LF_MODEL:-Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf}
UDF=${LF_UD_MODEL:-Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf}
BUNDLE=${LF_LOOP:-/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2}
DEPTH=${LF_DEPTH:-2}
FW_N=${LF_FW_N:-2}
GEN=${LF_GEN:-512}
TOTAL=${LF_TOTAL:-262144}
export WPROD_CARDS=$CARDS

case $ARM in
  loop|base)
    MKV=196608; MKH=884736; MBUDGET=983040
    [ "$ARM" = base ] && { MKV=262144; MKH=1179648; MBUDGET=1310720; }
    MODEL=$NVF; MDIR=/data/models/LLM/legion-models
    STRIP="--spec-draft --spec-depth-stop --expert-profile --mmproj --spec"
    EXTRA=(--resident-window-budget "$MBUDGET" --prefill-keep-cache 0 --prefill-staging-reuse true)
    [ "$ARM" = loop ] && EXTRA+=(--loop "$BUNDLE" --loop-depth "$DEPTH")
    [ -n "${LF_EXTRA:-}" ] && EXTRA+=($LF_EXTRA)
    TIER=/data/cache/conv-tier-lf-$ARM
    ;;
  prod)
    MKV=262144; MKH=1179648; MBUDGET=1310720
    MODEL=$UDF; MDIR=/data/models/LLM/legion-models
    BIN=${LF_PROD_BIN:-/data/work/legion/bin-wsprod.new}
    STRIP=""
    EXTRA=(--resident-window-budget "$MBUDGET")
    TIER=/data/cache/conv-tier-lf-prod
    ;;
  *) sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac

SUM=$OUT/summary-lf-$ARM.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
# One assignment per line: `export A=1 B=$A` expands every word before performing any of them, so
# the reference to A is still unbound under `set -u` (it killed the first 4-card launch, 2026-12-06 21:47).
export LB_URL="http://127.0.0.1:$PORT"
export AGG_URL="$LB_URL"
export RT_LADDER=cross
export LB_MODEL=qwen3.8-flash-next-test
export AGG_MODEL=qwen3.8-flash-next-test
export SB_URL="$LB_URL"
export SB_MODEL=qwen3.8-flash-next-test

[ -x "$BIN" ] || { say "NO BINARY ($BIN) - eval/loopq4-verify.sh installs bin-loopq4.new"; exit 3; }
[ "$ARM" != loop ] || [ -f "$BUNDLE/loop_adapter_mlx.json" ] || { say "NO BUNDLE at $BUNDLE"; exit 3; }
[ -f "$MDIR/$MODEL" ] || { say "NO MODEL $MDIR/$MODEL"; exit 3; }
say "arm=$ARM port=$PORT bin=$(basename "$BIN") sha=$(sha256sum "$BIN" 2>/dev/null | cut -c1-8)"
say "  model=$(basename "$MODEL") kv=$MKV+$MKH budget=$MBUDGET tier=$TIER"
say "  loop=$([ "$ARM" = loop ] && echo "$BUNDLE x$DEPTH" || echo none) strip=${STRIP:-none} extra=${EXTRA[*]:-}"

rm -rf "$TIER"; mkdir -p "$TIER/blocks" "$TIER/states"
envl=(ENV:LEGION_MODEL_DIR=$MDIR ENV:LEGION_MODEL=$MODEL
      ENV:LEGION_KV_VRAM=$MKV ENV:LEGION_KV_HOST=$MKH
      ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1)
[ -z "$STRIP" ] || envl+=("ENV:LEGION_STRIP=\"$STRIP\"")

say "booting (this stops the serving process for the measurement)"
if ! bash eval/wprod.sh bench "$BIN" "$PORT" "${envl[@]}" "${EXTRA[@]}" > "$OUT/lf-$ARM.boot" 2>&1; then
  say "BOOT-FAIL"; tail -14 "$OUT/lf-$ARM.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 4
fi
lg=$(ls -t logs/legion-$CARDS-*.log | head -1)
say "  log=$lg pid=$(pgrep -f "serve.*--gpus $CARDS" | head -1)"

if [ -x eval/boot-archive.py ]; then
  python3.11 eval/boot-archive.py "$CARDS" > "$OUT/lf-$ARM.archive" 2>&1; say "  archive rc=$?"
fi

# L0: the arm's own evidence. `looped core` is the route's signature; `memory plan` and
# `stage_mib` carry the arena's and the cards' peaks, which is where a loop boot shows its price.
for pat in "looped core" "expert cache layers" "resident window budget" "memory plan part=" \
           "KV cache" "veto_geometry" "WARN |ERROR "; do
  c=$(grep -acE "$pat" "$lg" 2>/dev/null || true)
  grep -aE "$pat" "$lg" 2>/dev/null | tail -2 | cut -c1-210 | sed "s/^/   [$pat] /" | tee -a "$SUM"
  [ "$c" = 0 ] && [ "$pat" != "WARN |ERROR " ] && [ "$pat" != "veto_geometry" ] \
    && [ "$ARM" != base ] && [ "$ARM" != prod ] && say "   MISSING [$pat]"
done
if [ "$ARM" = loop ] && ! grep -qa "looped core" "$lg"; then
  say "NO-LOOP-BOOT - the flag did not reach the engine"; exit 6
fi
python3.11 - "$lg" <<PY | sed 's/^/   /' | tee -a "$SUM"
import re, sys
t = open(sys.argv[1], errors="ignore").read()
for k in ["slots=(\\d+)", "gib=([\\d.]+)", "hit_rate=([\\d.]+)", "host_gib=([\\d.]+)",
          "device_tokens=(\\d+)", "budget=(\\d+)"]:
    print(k, sorted(set(re.findall(k, t)))[-4:])
peaks = [max(int(x) for x in m.split(",")) for m in re.findall(r"stage_mib=\[([\d, ]+)\]", t)]
print("stage_mib peak=%s MiB (physical 16384, %s), samples=%d"
      % (max(peaks) if peaks else "none",
         "OVERSHOOT" if peaks and max(peaks) > 16384 else "inside", len(peaks)))
PY

for step in $STEPS; do
  case $step in
    l0) : ;;                                  # already read above
    needle)
      # L0's fourth item, and free evidence on the two things the staged shape is for: a cold
      # prefill of ~185K tokens and the deep-window decode that follows it.
      say "  --- needle (deep window) ---"
      timeout ${LF_NEEDLE_TMO:-2400} python3.11 eval/qualLegion.py needle > "$OUT/$ARM.needle" 2>&1
      say "  needle rc=$?"; tail -2 "$OUT/$ARM.needle" | sed 's/^/   /' | tee -a "$SUM"
      ;;
    det)
      say "  --- determinism (det3r x3) ---"
      timeout 1200 python3.11 det3r.py > "$OUT/$ARM.det" 2>&1; say "  det rc=$?"
      tail -4 "$OUT/$ARM.det" | sed 's/^/   /' | tee -a "$SUM"
      ;;
    lad)
      say "  --- ladder (r5ktg) ---"
      timeout 2400 python3.11 eval/r5ktg.py > "$OUT/$ARM.lad" 2>&1; say "  ladder rc=$?"
      grep -E "^(s2k_x1|s8k_x4|c8k|c20k|c33k|c64k|m33k_x2|LADDER|AGG)" "$OUT/$ARM.lad" \
        | tail -12 | sed 's/^/   /' | tee -a "$SUM"
      ;;
    fw)
      say "  --- full window (${FW_N}x$TOTAL, gen $GEN) ---"
      timeout 3600 python3.11 eval/fullwindow.py run --n "$FW_N" --gen "$GEN" --total "$TOTAL" \
        > "$OUT/$ARM.fw" 2>&1
      say "  fullwindow rc=$?"; grep -E "^warm|^RESULT|^FULLWINDOW" "$OUT/$ARM.fw" \
        | sed 's/^/   /' | tee -a "$SUM"
      ;;
    panel)
      say "  --- panels (LCB40, GSM8K60) ---"
      ( cd /root/ac922-eval && timeout 5400 python3.11 eval_runner.py lcb --limit 40 \
          --out "/data/work/legion/$OUT/lf-$ARM-lcb.jsonl" --tag "lf-$ARM" ) > "$OUT/$ARM.lcb" 2>&1
      say "  lcb rc=$?"; tail -3 "$OUT/$ARM.lcb" | sed 's/^/   /' | tee -a "$SUM"
      ( cd /root/ac922-eval && timeout 5400 python3.11 eval_runner.py gsm8k --limit 60 \
          --out "/data/work/legion/$OUT/lf-$ARM-gsm.jsonl" --tag "lf-$ARM" ) > "$OUT/$ARM.gsm" 2>&1
      say "  gsm8k rc=$?"; tail -3 "$OUT/$ARM.gsm" | sed 's/^/   /' | tee -a "$SUM"
      ;;
    *) say "  unknown step $step" ;;
  esac
done

say "  final hit_rate: $(grep -aoE 'hit_rate=[0-9.]+' "$lg" | sort -u | tail -3 | tr '\n' ' ')"
say "  warn=$(grep -acE ' WARN | ERROR ' "$lg")  formations=$(grep -ac 'decode window formation' "$lg")  vetoes=$(grep -acE 'veto_geometry=[1-9]' "$lg")"
if [ "${LF_KEEP:-0}" = 1 ]; then
  say "$ARM left up on port $PORT (LF_KEEP=1) - stop it with: ./legion-lane.sh $CARDS stop"
else
  ./legion-lane.sh "$CARDS" stop > /dev/null 2>&1
  say "$ARM done, lane $CARDS down - production is NOT running: eval/wprod.sh restore"
fi
