#!/bin/bash
# loop-smoke - the flash-next NVFP4 pack booted with the looped core, on the 2-card dev lane.
#
# This is L0/L1 of docs/ac922-q4-loop-adapter.md section 21, and it exists because the pack is a
# released GGUF: `--loop` used to be a checkpoint-only route (the slot numbering happened during
# conversion), so the arm's whole mechanism is the fold at open time (`hf::loopq4::gguf`). The
# evidence that it ran is the boot line
#     looped core: layers 48 -> 64 slots (2 x [16, 32) passes 2), ...
# which a GGUF could not print before, and the adapter count in it - 210 for this bundle, the
# number of `.lora_a`/`.lora_b` pairs the loader found on projections that exist.
#
# Discipline: cards 2 and 5 only (`legion-lane.sh 2`), bound to loopback, on its own port, with its
# own conv-tier. The 4-card production lane is never touched by this script; it refuses to run if
# 2 or 5 is busy, and it stops its own lane on the way out (a leaked boot holds the cards).
#
#   bash eval/loop-smoke.sh              boot, read out, det x3, needle, stop
#   LOOP_KEEP=1 bash eval/loop-smoke.sh  leave the lane up for further probing
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
ENVF=${LOOP_ENV:-/data/work/legion/lane-loopq4.env}
CARDS=${LOOP_CARDS:-2}
PORT=${LOOP_PORT:-8096}
BIN=${LOOP_BIN:-/data/work/legion/bin-loopq4}
OUT=f5; mkdir -p "$OUT"
SUM=$OUT/summary-loop-smoke.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
log() { ls -t logs/legion-$CARDS-*.log 2>/dev/null | head -1; }
health() { curl -s -m 8 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health" 2>/dev/null; }
stop() { [ "${LOOP_KEEP:-0}" = 1 ] || { "$LANE" $CARDS stop > /dev/null 2>&1; say "lane $CARDS stopped"; }; }
trap stop EXIT INT TERM

say "loop-smoke cards=$CARDS port=$PORT bin=$(basename "$BIN") sha=$(sha256sum "$BIN" 2>/dev/null | cut -c1-8)"
[ -x "$BIN" ] || { say "NO BINARY - build first (eval/build-loop.sh)"; exit 3; }
[ -r "$ENVF" ] || { say "NO LANE ENV ($ENVF)"; exit 3; }
[ -d "${LOOP_BUNDLE:-/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2}" ] || { say "NO BUNDLE"; exit 3; }

# The two dev cards have to be empty, and they are not the production cards: check by index rather
# than trusting the lane, because a leaked arm on 2 or 5 fails the boot 20 seconds later, with a
# message that reads like a geometry problem.
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " '$1==2||$1==5 {if ($2+0>200) print $1"="$2"MiB"}')
[ -z "$busy" ] || { say "REFUSED, dev cards busy: $busy"; exit 4; }
other=$(pgrep -f -- "serve.*--gpus $CARDS( |$)" | head -1)
[ -z "$other" ] || { say "REFUSED, a $CARDS-card engine is already up (pid $other)"; exit 4; }
say "  preflight: cards 2,5 free; prod 4-card lane left as it is ($(pgrep -f "serve.*--gpus 4" | head -1 || echo none))"

if ! LEGION_LANE_ENV="$ENVF" LOOP_PORT="$PORT" $LANE $CARDS start > "$OUT/loop-smoke.boot" 2>&1; then
  say "BOOT-FAIL"; tail -25 "$OUT/loop-smoke.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 5
fi
lg=$(log); say "  up log=$(basename "$lg")"
tr "\0" " " < /proc/$(pgrep -f -- "serve.*--gpus $CARDS" | head -1)/cmdline 2>/dev/null \
  | grep -oE -- "--(loop|loop-depth|spec|gpus|ctx-size|kv-cache-tokens|expert)[^ ]*( [^ ]+)?" | sed 's/^/   argv /' | tee -a "$SUM"

# --- L0: the four things that say the loop is really running -------------------------------
# Legion has no `GEOMETRY-PASS` line - that is Strata's anchor, and the equivalent evidence here is
# the window-formation line with its veto counter (S69.19's ruling), so the two anchors below are
# the ones that can actually fail. `resident window budget` is a plan the 2-card shape may not ask
# for at all, so it is read, not required.
say "  --- L0 ---"
for pat in "looped core" "decode window formation" "expert cache layers" "memory plan part=.host" \
           "KV cache: a host tier" "resident window budget" " WARN | ERROR "; do
  c=$(grep -acE "$pat" "$lg" 2>/dev/null || true)
  grep -aE "$pat" "$lg" 2>/dev/null | tail -2 | cut -c1-210 | sed "s/^/   [$pat] /" | tee -a "$SUM"
  case $pat in
    " WARN | ERROR "|"resident window budget") : ;;
    *) [ "$c" = 0 ] && say "   MISSING [$pat]" ;;
  esac
done
grep -qa "looped core" "$lg" || { say "L0-FAIL no looped core line - the flag did not reach the engine"; exit 6; }
if ! grep -qa "layers 48 -> 64 slots (2 x \[16, 32) passes 2)" "$lg"; then
  say "L0-WARN the geometry is not the expected 48 -> 64 slots (2 x [16, 32))"
fi
say "  geometry: formations=$(grep -ac 'decode window formation' "$lg") vetoes=$(grep -acE 'veto_geometry=[1-9]' "$lg")"
ad=$(grep -aoE "[0-9]+ adapters" "$lg" | head -1 | cut -d" " -f1)
say "  adapters=$ad (section 21 expects 210)"
# The slots' weights must be aliases, not copies: a pack whose bytes were rewritten would show a
# second load of the same ranges, and the resident plan would grow accordingly.
python3.11 - "$lg" <<'PY' | sed 's/^/   /' | tee -a "$SUM"
import re, sys
t = open(sys.argv[1], errors="ignore").read()
for k in ["slots=(\\d+)", "gib=([\\d.]+)", "hit_rate=([\\d.]+)", "device_tokens=(\\d+)"]:
    print(k, sorted(set(re.findall(k, t)))[-4:])
peaks = [max(int(x) for x in m.split(",")) for m in re.findall(r"stage_mib=\[([\d, ]+)\]", t)]
print("stage_mib peak=%s MiB (2 x 15360 physical), samples=%d" % (max(peaks) if peaks else "none", len(peaks)))
PY

# --- the model still says the right thing ---------------------------------------------------
# `LOOP_NEEDLE=0` skips the 130K round trip (its ~850 s is the smoke's whole cost, and a rerun that
# only changes the expert arm does not need it again to trust the loader).
export LB_URL="http://127.0.0.1:$PORT" LB_MODEL=qwen3.8-flash-next-test LB_API_KEY="${LB_API_KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
if [ "${LOOP_NEEDLE:-1}" = 1 ]; then
  say "  --- needle (deep window) ---"
  timeout ${LOOP_NEEDLE_TMO:-1800} python3.11 eval/qualLegion.py needle > "$OUT/loop-smoke.needle" 2>&1
  say "  needle rc=$?"; tail -3 "$OUT/loop-smoke.needle" | sed 's/^/   /' | tee -a "$SUM"
fi

say "  --- L1: det x3 (same prompt, same output; not a bitwise claim) ---"
timeout 1200 python3.11 det3r.py > "$OUT/loop-smoke.det" 2>&1
say "  det3 rc=$?"; tail -6 "$OUT/loop-smoke.det" | sed 's/^/   /' | tee -a "$SUM"

# Single-stream rates, read from the engine's own `request done` line rather than from the client's
# wall: completion/wall counts the prefill against `tg`, which is how the first pass came back
# reading 0.08 tok/s for a stream the engine had logged at 15.
say "  --- single-stream rates (diagnostic only: section 21's primary measure is the task wall) ---"
timeout ${LOOP_TG_TMO:-2400} python3.11 - "$PORT" "$lg" ${LOOP_TG_K:-400 1200} <<'PY' | sed 's/^/   /' | tee -a "$SUM"
import json, os, re, sys, time, urllib.request
port, lg = sys.argv[1], sys.argv[2]
keys = [int(x) for x in sys.argv[3:]]
key = os.environ["LB_API_KEY"]
# The engine's own counters, from the field names it actually prints (`request done`): prefill
# seconds and decode tok/s, plus the two link rates that say whether a window is bandwidth-bound.
GET = (("prompt_tokens", r"prompt_tokens=(\d+)"), ("cached", r"cached_tokens=(\d+)"),
       ("prefill_s", r"prefill_seconds=([\d.]+)"), ("decode_tg", r"decode_tok_s=([\d.]+)"),
       ("pf_link", r"prefill_link_gb_s=([\d.]+)"), ("dec_link", r"decode_link_gb_s=([\d.]+)"))
for k in keys:
    body = {"model": "qwen3.8-flash-next-test", "max_tokens": 96, "temperature": 0,
            "messages": [{"role": "user", "content":
                ("Kestrel coupling 7: rated 41.5 Nm, audited every 900 hours.\n" * k)
                + "\nIn one short sentence: what torque is the Kestrel coupling rated at?"}]}
    req = urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % port,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-api-key": key, "Authorization": "Bearer " + key})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=1500) as x:
            r = json.loads(x.read())
        u = r.get("usage", {})
        tail = open(lg, errors="ignore").read()[-400000:]
        line = [l for l in tail.splitlines() if "request done" in l][-1]
        got = {f: (re.search(p, line).group(1) if re.search(p, line) else "-") for f, p in GET}
        pt, ps = float(got["prompt_tokens"] or 0), float(got["prefill_s"] or 0)
        print("k=%d wall=%.1fs engine: prompt=%s cached=%s prefill_s=%s pp=%.1f tok/s decode_tg=%s"
              " pf_link=%s GB/s dec_link=%s GB/s"
              % (k, time.time() - t0, got["prompt_tokens"], got["cached"], got["prefill_s"],
                 pt / ps if ps else 0.0, got["decode_tg"], got["pf_link"], got["dec_link"]))
    except Exception as e:
        print("k=%d FAILED %r" % (k, e))
PY
say "  warn/err=$(grep -acE ' WARN | ERROR ' "$lg")"
stop
say "loop-smoke done - $( [ "${LOOP_KEEP:-0}" = 1 ] && echo "lane left up on $PORT" || echo "lane down, cards 2,5 free" )"
