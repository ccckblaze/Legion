#!/bin/bash
# 2sh-verify - does --loop-share-weights pay for itself? (docs/ac922-q4-loop-adapter.md 26, 28)
#
# Two boots of the SAME binary on the 2-card dev lane (cards 2,5), the same shape, one variable:
# LEGION_LOOP_SHARE=0 (every slot its own copy of the core) then =1 (an extra pass's slots read
# the pass that owns them). The load's own account is the evidence:
#   `loop share:`                 what the layout decided, and why
#   `memory plan part="CUDA0/1"`  weights / kv_vram / other / expert_cache per GPU
#   `memory plan part="host"`     expert_host_mib (the 21.6 GiB the arena copies cost)
#   `expert cache`                keys, slots, GiB: 48 keys and MORE slots is the prize
# then the same speed cells (123K C1/C2/C4) and det x3. Sharing moves no arithmetic, so the two
# arms' det digests must be equal; where they are not, it is a numerics change and the quality
# chain, not a capacity win.
#
#   bash eval/2sh-verify.sh              both arms, cells and det
#   PLAN_ONLY=1 bash eval/2sh-verify.sh  both boots, the memory account only (no load)
#
# Discipline: cards 2 and 5 only, loopback, own port, own conv-tier, refuses while either dev card
# is busy, and stops its own lane on the way out (a leaked boot holds the cards).
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OUT=f5; mkdir -p "$OUT"
SUM=$OUT/summary-2sh.txt
CARDS=${SH_CARDS:-2}
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
log() { ls -t logs/legion-$CARDS-*.log 2>/dev/null | head -1; }
health() { curl -s -m 8 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$1/health" 2>/dev/null; }

arm() { # arm <off|on>
  local a=$1 port lg
  local env=eval/lane-2sh-$a.env
  port=$(sed -n 's/.*LOOP_PORT:-\([0-9]*\)}.*/\1/p' "$env" | head -1)
  say "== arm $a (port $port, env $env)"
  if ! LEGION_LANE_ENV="/data/work/legion/$env" $LANE $CARDS restart > "$OUT/2sh-$a.boot" 2>&1; then
    say "   BOOT-FAIL"; tail -20 "$OUT/2sh-$a.boot" | sed 's/^/   /' | tee -a "$SUM"; return 1
  fi
  for _ in $(seq 1 120); do [ "$(health $port)" = 200 ] && break; sleep 3; done
  [ "$(health $port)" = 200 ] || { say "   NO-HEALTH"; return 1; }
  lg=$(log); say "   log=$(basename "$lg")"
  # The account the boot itself keeps.
  {
    grep -aE "loop share:" "$lg" | tail -2
    grep -aE "looped core:" "$lg" | tail -1
    grep -aE 'memory plan part=' "$lg" | tail -4
    grep -aE "expert cache( |$)" "$lg" | tail -2
  } > "$OUT/2sh-$a.plan.txt" 2>&1
  sed 's/^/   /' "$OUT/2sh-$a.plan.txt" | cut -c1-230 | tee -a "$SUM"
  if [ "${PLAN_ONLY:-0}" = 1 ]; then
    $LANE $CARDS stop > /dev/null 2>&1; say "   lane stopped (plan-only)"
    return 0
  fi
  # The speed cells: 123K at C1/C2/C4, same fixture as every other arm of the table.
  AGG_URL="http://127.0.0.1:$port" AGG_MODEL=qwen3.8-flash-next-test \
    AGG_OUT=/data/work/legion/aggarm-2sh.jsonl LB_API_KEY=$KEY \
    python3 aggarm.py "2sh-$a" 123000 300 2>&1 | grep -E "^2sh-|agg" | tail -4 | sed 's/^/   /' | tee -a "$SUM"
  # det x3, and its digest: the two arms must print the same one.
  DETPORT=$port LB_API_KEY=$KEY python3 det3.py 2>&1 | tail -3 | sed 's/^/   /' | tee -a "$OUT/2sh-$a.det"
  $LANE $CARDS stop > /dev/null 2>&1; say "   lane stopped"
}

: > "$SUM"
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
  | awk -F", " -v c="$CARDS" 'c==2 && ($1==2||$1==5) {if ($2+0>200) print $1"="$2"MiB"}')
[ -z "$busy" ] || { say "REFUSED, dev cards busy: $busy"; exit 4; }
say "2sh-verify: sharing the looped core's backbone, 2 cards, $(date -Is)"
say "  preflight: cards free; 4-card lane $(pgrep -f 'serve.*--gpus 4' | head -1 || echo down)"
arm off; arm on

# One table out of the two accounts: the numbers 26 billed, per GPU and on the host.
python3.11 - "$OUT" <<'PY' | tee -a /data/work/legion/f5/summary-2sh.txt
import re, sys, pathlib
want = ("weights_mib", "kv_vram_mib", "other_mib", "expert_cache_mib", "free_mib",
        "expert_host_mib")
def read(name):
    p = pathlib.Path(sys.argv[1]) / f"2sh-{name}.plan.txt"
    if not p.exists():
        return None
    t = p.read_text(errors="ignore")
    out = {}
    # Summed per part name: with a device under several pipeline positions, one GPU prints
    # several lines and its account is their sum.
    for line in t.splitlines():
        m = re.search(r'part="([^"]+)"', line)
        if not m:
            continue
        for k in want:
            v = re.search(rf'{k}=(\d+)', line)
            if v:
                out[f"{m.group(1)}.{k}"] = out.get(f"{m.group(1)}.{k}", 0) + int(v.group(1))
        if re.match(r"\S* ?expert cache layers=", line) or " expert cache layers=" in line:
            for k in ("layers", "slots"):
                v = re.search(rf'{k}=(\d+)', line)
                if v:
                    out[f"cache.{k}"] = int(v.group(1))
    s = re.search(r'loop share: (.*)', t)
    out["note"] = (s.group(1)[:60] + "...") if s else "-"
    return out
off, on = read("off"), read("on")
if not off or not on:
    print("  no plans to compare"); raise SystemExit
keys = sorted(set(off) | set(on))
print("  %-26s %12s %12s %10s" % ("account", "share off", "share on", "delta"))
for k in keys:
    a, b = off.get(k), on.get(k)
    if isinstance(a, int) and isinstance(b, int):
        print("  %-26s %12d %12d %+10d" % (k, a, b, b - a))
    elif k == "note":
        print("  %-26s %s | %s" % (k, a, b))
PY
say "2sh-verify done"
