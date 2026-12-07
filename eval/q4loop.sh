#!/bin/bash
# q4loop - boot Qwen4-35B-A3B-NVFP4 with the looped core and measure it (AC922, 4 cards).
#
# The adapter turns the 40-layer checkpoint into 72 slots: three passes over layers [12, 28), each
# entered by a workspace gate and cross-fed by four mixers, the sidecar's matrices folded into the
# checkpoint's name space at load. The engine therefore runs a deeper network over the same expert
# set, at 1.8x the K/V per token (10 QSA layers -> 18, 30 recurrent states -> 54).
#
# What this arm has to say for itself before any number means anything:
#   `looped core: layers 40 -> 72 slots (3 x [12, 28) passes), ...` - no line, no loop;
#   GEOMETRY-PASS at the window the lane pins;
#   det x3, the short-window ladder and the full-window concurrency, against the same binary
#     booted with Q4_NOLOOP=1, which is the honest control: --spec has to go in both arms, because
#     the MTP head lives at block 40 and the loop reuses that slot for a core pass.
#
# usage: Q4_BIN=/data/work/legion/bin-q4loop.new bash eval/q4loop.sh   # the looped arm
#        Q4_NOLOOP=1 bash eval/q4loop.sh                              # the control arm
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5
PORT=${Q4_PORT:-8097}
BIN=${Q4_BIN:-/data/work/legion/bin-q4loop.new}
DIR=/data/models/LLM/Qwen4-35B-A3B-NVFP4
BUNDLE=${Q4_LOOP:-/data/models/LLM/Looped-Qwen4-35B-A3B/sushi/default_t3}
DEPTH=${Q4_DEPTH:-3}
NOLOOP=${Q4_NOLOOP:-0}
TIER=${Q4_TIER:-/data/cache/conv-tier-q4loop}
# Cards 2 and 5 are the dev lane (`legion-lane.sh 2` pins CUDA_VISIBLE_DEVICES=2,5), so a smoke
# boot there leaves the 4-card production alone. `wprod.sh` reads WPROD_CARDS for both the stop
# and the log match, so the arm's bookkeeping stays on its own lane.
CARDS=${Q4_CARDS:-4}
SMOKE=${Q4_SMOKE:-0}
export WPROD_CARDS=$CARDS
# From bin-share.new (M1 + Design B, docs 28.3) the engine splits a looped core ITSELF: a GPU
# runs the owner pass and the alias passes as two pipeline positions on one device, so no
# `--layer-split` is needed and one copy of the backbone is loadable. Q4_AUTOSPLIT=1 boots that
# shape; the manual boundaries above stay the default so the December 6 arms still reproduce.
AUTOSPLIT=${Q4_AUTOSPLIT:-0}
# The NVFP4 fused expert op (the 4sh arms' verdict: without it every expert product runs through
# `mul_mat_id` and the arm measures the wrong thing). Q4_FUSED=0 restores the old route.
FUSED=${Q4_FUSED:-1}
# `--loop-share-weights` defaults ON in bin-share.new; Q4_SHARE=0 boots the taxed copy shape.
SHARE=${Q4_SHARE:-1}
# The 1M regime (docs 30): the checkpoint's context is 1048576, so the window the lane pins and
# the host tier's token count both have to be asked for. A looped core costs `1.8x` KV per token
# (10 QSA layers -> 18), so a 1M stream needs ~1.88M KV tokens of pool: 258368 on the devices,
# the rest on the host tier. `Q4_KVHOST=0` keeps the lane's own default (the 262K regime).
CTX=${Q4_CTX:-262144}
KVHOST=${Q4_KVHOST:-0}
FMTOTAL=${Q4_FW_TOTAL:-262144}
# `--layer-split` names the stage *boundaries*, not the sizes: `n_stages = len + 1`
# (`src/engine/lm/layout.rs:178,213`), so three numbers make four stages and `Layout::plan` asks
# for four GPUs. Four cards, one stage per pass: `28,44,60` gives [0,28) with the prelude and
# pass 0, then [28,44) [44,60) [60,72). Since `Q4Loop::prev` (docs 28.6) a pass MAY be cut inside
# its core - the entry's `s_prev` crosses that boundary on the second aux channel, so the
# balanced shape `Q4_AUTOSPLIT=1` searches for (k=2 groups, ten stages, 18 slots/GPU) builds too.
# Two cards: one boundary at 28, so stage 1 holds both extra passes and the coda whole.
# (A `${VAR:-$(...)}` default that reads a variable defined further down expands to nothing, and
# an empty `--layer-split` reaches the argv: set the shape after CARDS, in plain statements.)
if [ "$CARDS" = 2 ]; then
  SPLIT=${Q4_SPLIT:-28}
  # Two cards carry the same KV at 1.8x, so the window budget has to be asked for, not assumed.
  BUDGET=${Q4_BUDGET:-524288}
else
  # The control arm has 40 slots, so its boundaries are 10/20/30 - which is also what the engine
  # picks on its own (`stages=[0..10, 10..20, 20..30, 30..40]`), so the pair differs by `--loop`
  # alone. The looped arm names the pass heads, and a 40-layer file cannot carry 44/60.
  SPLIT=${Q4_SPLIT:-$([ "$NOLOOP" = 1 ] && echo 10,20,30 || echo 28,44,60)}
  BUDGET=${Q4_BUDGET:-1310720}
fi
TAG=$([ "$NOLOOP" = 1 ] && echo q4loop-base || echo q4loop)
SUM=$OUT/summary-$TAG.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c "source /data/work/legion/lane.env >/dev/null 2>&1; printf %s \"\${LEGION_API_KEY:-\${LB_API_KEY:-}}\"")
export LB_URL="http://127.0.0.1:$PORT"; export AGG_URL="$LB_URL"; export RT_LADDER=cross
export LB_MODEL=qwen3.8-flash-next-test; export AGG_MODEL=qwen3.8-flash-next-test

[ -x "$BIN" ] || { say "NO BINARY ($BIN) - build first (eval/build-loop.sh)"; exit 3; }
[ -f "$DIR/config.json" ] || { say "NO CHECKPOINT"; exit 3; }
if [ "$NOLOOP" != 1 ]; then
  [ -f "$BUNDLE/loop_adapter_mlx.json" ] || { say "NO BUNDLE at $BUNDLE"; exit 3; }
fi
say "$TAG start port=$PORT bin=$(basename "$BIN") sha=$(sha256sum "$BIN" 2>/dev/null | cut -c1-8) split=$SPLIT budget=$BUDGET bundle=$([ "$NOLOOP" = 1 ] && echo none || echo "$BUNDLE x$DEPTH")"

# `wprod.sh bench` stops the lane (it does not firewall it) and binds the arm to 127.0.0.1 on
# $PORT, so no production request can reach the measurement. LEGION_STRIP drops the flags that
# belong to the other model or to a head the loop cannot carry: the flash-next MTP draft, its
# expert profile (trained on a different expert set), the vision tower, and `--spec` itself.
LOOPARGS=()
[ "$NOLOOP" = 1 ] || LOOPARGS=(--loop "$BUNDLE" --loop-depth "$DEPTH")
# A 2-card arm carries two extra passes on one stage, so the smoke usually has to shrink the
# window it asks that stage to hold: `Q4_EXTRA` is where those knobs go, last-wins against the
# lane's own copy of the same flag.
[ -n "${Q4_EXTRA:-}" ] && LOOPARGS+=(${Q4_EXTRA})
if ! bash eval/wprod.sh bench "$BIN" "$PORT" \
     ENV:LEGION_MODEL_DIR=/data/models/LLM ENV:LEGION_MODEL=Qwen4-35B-A3B-NVFP4 \
     "ENV:LEGION_STRIP=\"--spec-draft --spec-depth-stop --expert-profile --mmproj --spec\"" \
     ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=0 ENV:LEGION_NVFP4_FUSED=$FUSED \
     ENV:LEGION_LOOP_SHARE=$([ "$SHARE" = 1 ] && echo true || echo false) \
     ENV:LEGION_CTX=$CTX $([ "$KVHOST" = 0 ] || echo ENV:LEGION_KV_HOST=$KVHOST) \
     --conv-disk "$TIER" --resident-window-budget "$BUDGET" \
     $([ "$AUTOSPLIT" = 1 ] || echo --layer-split "$SPLIT") \
     "${LOOPARGS[@]}" \
     > "$OUT/$TAG.boot" 2>&1; then
  say "BOOT-FAIL"; tail -25 "$OUT/$TAG.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 5
fi
lg=$(ls -t logs/legion-$CARDS-*.log | head -1); say "  up log=$(basename "$lg")"
# Match THIS lane's engine by `--gpus $CARDS`: a plain `bin-.* serve` pgrep finds the oldest
# legion on the box, which on 2026-12-07 was the 4-card q4arms boot - the arm then reports the
# other lane's argv (`--spec mtp` on a stripped loop boot) and the audit line lies.
for p in $(pgrep -f "serve"); do
  if tr "\0" " " < /proc/$p/cmdline 2>/dev/null | grep -qE -- "--gpus $CARDS([^-]|$)"; then
    tr "\0" " " < /proc/$p/cmdline \
      | grep -oE -- "--(loop|loop-depth|layer-split|spec)[ =][^ ]*" | tr "\n" " " \
      | sed 's/^/   argv /' | tee -a "$SUM"; echo | tee -a "$SUM"
    break
  fi
done
# `GEOMETRY-PASS` is a Strata-era anchor that Legion never prints (docs/ac922-q4-loop-adapter.md
# §8.1 疑点2). The equivalent evidence here is the window-formation line and its veto counter.
for pat in "looped core" "model: .*safetensors checkpoint" "expert cache layers" \
           "KV cache: a host tier" "resident window budget" "veto_geometry" "WARN |ERROR "; do
  c=$(grep -acE "$pat" "$lg" 2>/dev/null || true)
  grep -aE "$pat" "$lg" 2>/dev/null | tail -2 | cut -c1-200 | sed "s/^/   [$pat] /" | tee -a "$SUM"
  # `veto_geometry` only appears once a decode window forms, so its absence at boot says nothing;
  # the real veto count is read from the finished log at the end of the arm.
  if [ "$c" = 0 ] && [ "$pat" != "WARN |ERROR " ] && [ "$pat" != "veto_geometry" ]; then
    say "   MISSING [$pat]"
  fi
done
if [ "$NOLOOP" != 1 ] && ! grep -qa "looped core" "$lg"; then
  say "NO-LOOP-BOOT - the flag did not reach the engine"; exit 6
fi
python3.11 - "$lg" <<'PY' | sed 's/^/   /' | tee -a "$SUM"
import re, sys
t = open(sys.argv[1], errors="ignore").read()
for k in ["slots=(\\d+)", "gib=([\\d.]+)", "hit_rate=([\\d.]+)", "host_gib=([\\d.]+)",
          "device_tokens=(\\d+)", "budget=(\\d+)"]:
    print(k, sorted(set(re.findall(k, t)))[-4:])
PY
# The boot plan reserves `kv_vram_mib` but the deep window kept allocating past `total_mib`
# (15793 of 15360 at 168K on two cards), so the honest number is the peak, not the reservation.
python3.11 - "$lg" <<'PY' | sed 's/^/   /' | tee -a "$SUM"
import re, sys
t = open(sys.argv[1], errors="ignore").read()
peaks = [max(int(x) for x in m.split(",")) for m in re.findall(r"stage_mib=\[([\d, ]+)\]", t)]
last = [max(int(x) for x in m.split(",")) for m in re.findall(r"stage_mib=\[([\d, ]+)\]", t)][-3:]
print("stage_mib peak=%s MiB (physical 15360; %s), last=%s, samples=%d"
      % (max(peaks) if peaks else "none",
         "OVERSHOOT" if peaks and max(peaks) > 15360 else "inside", last, len(peaks)))
PY
if [ "$SMOKE" = 1 ]; then
  # The needle block is ~26 tokens per line, so the window is named in thousands of lines:
  # 160 -> ~4.2K, 5000 -> ~130K, 6500 -> ~168K.
  K=${Q4_SMOKE_K:-5600}
  say "  --- smoke: one ~$((K * 26)) token request ---"
  timeout 1200 python3.11 - "$PORT" "$K" <<'PY2' | sed 's/^/   /' | tee -a "$SUM"
import json, os, sys, urllib.request, time
port = sys.argv[1]
k = int(sys.argv[2])
key = os.environ["LB_API_KEY"]
body = {"model": "qwen3.8-flash-next-test", "max_tokens": 128, "temperature": 0,
        "messages": [{"role": "user", "content": ("REFERENCE DOC 7: the Kestrel coupling is rated "
            "at 41.5 Nm and audited every 900 hours.\n" * k)
            + "\nIn one short sentence: what torque is the Kestrel coupling rated at?"}]}
req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port,
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json",
    "x-api-key": key, "Authorization": "Bearer " + key})
t0 = time.time()
with urllib.request.urlopen(req, timeout=1200) as x:
    r = json.loads(x.read())
u = r.get("usage", {})
m = r["choices"][0]["message"]
print("smoke wall=%.1fs prompt=%s completion=%s" % (time.time() - t0,
      u.get("prompt_tokens"), u.get("completion_tokens")))
# Legion answers a thinking model through `reasoning_content` (`src/server/routes/chat.rs:64`),
# so reading only `content` reports an empty string for every request, looped or not.
print("smoke text:", repr(((m.get("content") or "")
      + (m.get("reasoning_content") or m.get("reasoning") or ""))[:300]))
PY2
  say "  smoke rc=$?"
  ./legion-lane.sh "$CARDS" stop > /dev/null 2>&1
  say "$TAG smoke done - production (if it was up) is untouched; else eval/wprod.sh restore"
  exit 0
fi
if [ "${Q4_DET:-1}" = 1 ]; then
  say "  --- determinism ---"
  timeout 900 python3.11 det3r.py >> "$OUT/$TAG.det" 2>&1; say "  det3 rc=$?"; tail -3 "$OUT/$TAG.det" | sed 's/^/   /' | tee -a "$SUM"
else
  say "  determinism skipped (Q4_DET=0): a shape arm changes greedy, so its digests are not comparable"
fi
say "  --- short-window ladder ---"
if [ "${Q4_LADDER:-1}" = 1 ]; then
  timeout 1800 python3.11 eval/r5ktg.py > "$OUT/$TAG.lad" 2>&1; say "  ladder rc=$?"
else
  say "  ladder skipped (Q4_LADDER=0)"
fi
grep -E "^(s2k_x1|s8k_x4|c8k|c20k|c33k|c64k|m33k_x2|LADDER|AGG)" "$OUT/$TAG.lad" | tail -10 | sed 's/^/   /' | tee -a "$SUM"
say "  --- 123K concurrency cells (the q4arms fixture: C1/C2/C4 in one call) ---"
if [ "${Q4_AGG:-1}" = 1 ]; then
  AGG_URL="http://127.0.0.1:$PORT" AGG_MODEL=qwen3.8-flash-next-test LB_API_KEY=$KEY \
    AGG_OUT=${Q4_AGG_OUT:-/data/work/legion/aggarm-q4loop.jsonl} \
    timeout ${Q4_AGG_TMO:-3600} python3 eval/aggarm.py "$TAG" ${Q4_AGG_WIN:-123000} ${Q4_AGG_DTOK:-300} \
    2>&1 | grep -E "^$TAG|agg|C[124]" | tail -6 | sed 's/^/   /' | tee -a "$SUM"
  say "  agg rc=${PIPESTATUS[0]} ledger=$(basename ${Q4_AGG_OUT:-aggarm-q4loop.jsonl})"
fi
say "  --- full window ---"
if [ "${Q4_FW:-1}" = probe ]; then
  # One cold long prefill, no byte-exact calibration: PP is a rate, and fullwindow's repeated
  # 1M posts cannot finish inside one night at these speeds (docs 31.3). The engine's own
  # `request done` line carries the matching prefill_seconds.
  AB_URL="http://127.0.0.1:$PORT" timeout ${Q4_FW_TMO:-2400} python3.11 eval/pplong.py > "$OUT/$TAG.fw" 2>&1
  say "  probe rc=$?"; cat "$OUT/$TAG.fw" | sed "s/^/   /" | tee -a "$SUM"
elif [ "${Q4_FW:-1}" != 1 ]; then
  say "  full window skipped (Q4_FW=$Q4_FW): the lane cannot hold n x 262144 at this card count"
else
AB_TIMEOUT=${Q4_AB_TMO:-3600} timeout ${Q4_FW_TMO:-2400} python3.11 eval/fullwindow.py run --n ${Q4_FW_N:-2} --gen ${Q4_FW_GEN:-512} --total $FMTOTAL > "$OUT/$TAG.fw" 2>&1
say "  fullwindow rc=$?"; grep -E "^warm|^RESULT|^FULLWINDOW" "$OUT/$TAG.fw" | sed 's/^/   /' | tee -a "$SUM"
fi
grep -aoE "hit_rate=[0-9.]+" "$lg" | sort -u | tail -3 | tr "\n" " " | sed 's/^/   final /' | tee -a "$SUM"; echo | tee -a "$SUM"
say "  warn=$(grep -acE ' WARN | ERROR ' "$lg")"
# Read at the end, when decode windows have actually formed: a non-zero veto count means the
# window the ladder measured was not the window the plan asked for.
say "  geometry: formations=$(grep -ac 'decode window formation' "$lg") vetoes=$(grep -aE 'veto_geometry=[1-9]' "$lg" | wc -l)"
./legion-lane.sh "$CARDS" stop > /dev/null 2>&1
say "$TAG done (lane $CARDS down) - production restore only if this lane held it: eval/wprod.sh restore"
