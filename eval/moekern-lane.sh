#!/bin/bash
# moekern-lane.sh - does MoeKernel::Auto's 64-token threshold cost the UD line anything?
#
# Why: production decode steps carry 1-3 tokens (measured on the 2026-12-06 14:18 boot: 470 decode
# steps, all rows=1, verify=true), and `auto` only reaches the fused expert op at >=64 tokens
# (src/model/core.rs: MOE_FFN_MIN_TOKENS). So the fused op never runs at UD decode - the same shape
# of silent path exclusion R5n found behind NVFP4's "sm_70 has no FP4 MMA" verdict. Forcing it
# (`LEGION_MOE_KERNEL=fused`) is a config-only arm, but it moves output (the op's F16 activations
# and F32 sums against ggml's Q8_1 MMQ), so a win is a quality-gated vote, not a free flag.
#
# The arm certifies itself: `expert fused: a small step on the fused expert op` must appear on the
# fused boots and must NOT appear on the auto boots. A boot that answers /health without a
# `model loaded` line is refused (seen: a hand-rolled boot without CUDA_VISIBLE_DEVICES loaded
# nothing and "served" 150 tokens in 0.9 s, which reads as a 2x win).
#
# dev lane: cards 2,5 through legion-lane.sh (it pins CUDA_VISIBLE_DEVICES), loopback only,
# a port nobody was told about, and its own conv-tier dir so it cannot share production's.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=${OUT:-/data/work/logs/moekern}; mkdir -p "$OUT"
BIN=${BIN:-/data/work/legion/bin-moe.log.new}
LANE=${LANE:-/data/work/legion/lane.env.moekern}
PORT=${PORT:-8096}
[ -r "$LANE" ] || { cp lane.env "$LANE" && echo "export LEGION_BIN=$BIN" >> "$LANE"; }
KEY=$(bash -c "source $LANE >/dev/null 2>&1; printf %s \"\${LEGION_API_KEY:-}\"")
[ -n "$KEY" ] || { echo "no api key in $LANE" >&2; exit 3; }
# A small context and a small host tier on purpose: the question is which expert kernel a 1-3 token
# step takes, which does not depend on window depth, and a 262K boot would compete with production
# for the host tier and the memory controllers.
export LEGION_LANE_ENV=$LANE LEGION_PORT=$PORT LEGION_HOST_BIND=127.0.0.1
export LEGION_CTX=32768 LEGION_KV_VRAM=32768 LEGION_KV_HOST=262144
export LEGION_ARM="--conv-disk /data/cache/conv-tier-moekern --conv-disk-gib 64"
say() { echo "$(date +%F_%H:%M:%S) $*" | tee -a "$OUT/chain.log"; }
ladder() { python3.11 - "$PORT" "$KEY" <<'PYEOF'
import json, sys, time, urllib.request, concurrent.futures as cf
port, key = sys.argv[1], sys.argv[2]
UNIT = ("The logistics board asked for a quarterly note on depot throughput and yard dwell, ")
FILL = UNIT * 2100          # ~178k chars, sliced below
def tokens(chars):
    return int(chars / 6.16)          # measured: 9000 chars -> 1461 prompt_tokens on this filler
def ask(prompt, maxtok):
    body = json.dumps({"model": "qwen3.8-flash-next-test", "prompt": prompt,
                       "max_tokens": maxtok, "temperature": 0}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r), time.time() - t0
def unit(tag, chars, maxtok, n):
    prompts = [FILL[:chars] + f"\n\nNote {i}: finish the sentence," for i in range(n)]
    t0 = time.time()
    with cf.ThreadPoolExecutor(n) as ex:
        out = list(ex.map(lambda q: ask(q, maxtok), prompts))
    wall = time.time() - t0
    ct = [d["usage"]["completion_tokens"] for d, _ in out]
    pt = [d["usage"]["prompt_tokens"] for d, _ in out]
    def text_of(d):
        ch = d.get("choices") or []
        return (ch[0].get("text") or "") if ch else ""
    ts = [text_of(d) for d, _ in out]
    bad = any(len(t.strip()) < 20 for t in ts) or len(set(ts)) != len(ts)
    print(json.dumps({"unit": tag, "n": n, "ptok": sum(pt), "ctok": sum(ct),
                      "wall_s": round(wall, 2), "agg_tps": round(sum(ct) / wall, 2),
                      "per_stream_tps": [round(c / w, 2) for c, (d, w) in zip(ct, out)],
                      "pp_tps": round(sum(pt) / wall, 1), "degenerate": bad}), flush=True)
unit("s2k_x1", 12000, 200, 1)
unit("c11k_x4", 71000, 200, 4)
unit("c11k_x4b", 71000, 200, 4)
PYEOF
}
arm() { local tag=$1 mode=$2
  ./legion-lane.sh 2 stop >/dev/null 2>&1; sleep 6
  say "$tag($mode) booting bin=$(basename "$BIN")"
  LEGION_MOE_KERNEL="$mode" ./legion-lane.sh 2 start > "$OUT/$tag.start" 2>&1
  local L; L=$(ls -t logs/legion-2-*.log 2>/dev/null | head -1)
  if ! grep -q "model loaded" "$L" 2>/dev/null; then
    say "$tag NO-MODEL-ARM void (log=$L)"; tail -8 "$L" 2>/dev/null | tee -a "$OUT/chain.log"; return 6; fi
  say "$tag loaded: $(grep -m1 'model loaded' "$L" | sed 's/.*model loaded //' | cut -c1-100)"
  ladder > "$OUT/$tag.ladder" 2>&1
  # Certify after the ladder: the line can only come from a step that actually decoded, so
  # checking it at boot time is a false negative (it was, on the first run of this script).
  local n; n=$(grep -c "expert fused: a small step" "$L" 2>/dev/null)
  local sz; sz=$(grep -oE "decode step timing step=[0-9]+ rows=[0-9]+ verify=\w+" "$L" | sed -E "s/.*rows=/rows=/;s/ step.*timing//" | sort -u | head -3 | tr '\n' ' ')
  if [ "$mode" = fused ]; then
    [ "${n:-0}" -gt 0 ] && say "$tag CERTIFIED: fused ran on ${n} small steps (${sz})" \
      || say "$tag VOID: forced arm never reached a small step (${sz})"
  else
    [ "${n:-0}" -eq 0 ] && say "$tag auto baseline: no small step reached the op (${sz})" \
      || say "$tag NOTE: auto took the op on ${n} small steps too (${sz})"
  fi
  say "$tag -> $(tr '\n' '|' < "$OUT/$tag.ladder")"
  cp -f "$L" "$OUT/$tag.engine" 2>/dev/null; }
arm A auto; arm B fused; arm A2 auto; arm B2 fused
./legion-lane.sh 2 stop >/dev/null 2>&1
say "MOEKERN-LANE-DONE"
