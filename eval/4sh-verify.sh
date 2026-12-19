#!/bin/bash
# 4sh-verify - does the capacity-tax fix hold on the PRODUCTION shape (4 cards, Design B)?
#
# The 2-card arm (2sh-verify.sh) proved M1's accounting on a layout where one GPU happens to
# hold both passes. Design B (`layout::loop_split`, docs/ac922-q4-loop-adapter.md 28.3) is the
# general case: a GPU runs two pipeline stages, so the shared backbone stays on one device even
# when four GPUs split the 64-slot model. The expected shape at g=4, T=2, core [16,32):
#
#   cuts=[8,16,24,32,40,48,56]  devs=[0,1,2,3,2,3,0,1]  (8 stages, 16 slots/GPU, zero weight copies)
#
# Same binary, same shape, one variable: LEGION_LOOP_SHARE=false then true. Evidence per boot:
#   `loop share:`                 accepted, or why the layout refused
#   `looped core:`                the bundle's geometry line (48 -> 64 slots)
#   `memory plan part=`           per-GPU lines: a shared GPU prints TWICE, its account is the sum
#   `expert cache layers=`        48 keys and more slots is the prize
# then the speed cells (123K C1/C2/C4) and det x3 - the digests must match across arms.
#
#   bash eval/4sh-verify.sh              full: both boots, plan + cells + det + full window
#   PLAN_ONLY=1 bash eval/4sh-verify.sh plan-only: boot, read the account, stop
#
# Discipline: cards 0,1,3,4 (the production four), loopback, own ports (8196 off / 8096 on),
# own conv-tiers, own state dirs, refuses while any production card is busy, stops its own
# lane on the way out.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OUT=f5; mkdir -p "$OUT"
SUM=$OUT/summary-4sh.txt
CARDS=4
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
log() { ls -t logs/legion-$CARDS-*.log 2>/dev/null | head -1; }
health() { curl -s -m 8 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$1/health" 2>/dev/null; }

arm() { # arm <off|on>
  local a=$1 port lg lpath envfile
  envfile=/data/work/legion/eval/lane-4sh-$a.env
  port=$(sed -n 's/.*LOOP_PORT:-\([0-9]*\)}.*/\1/p' "$envfile" | head -1)
  say "== arm $a (port $port, env $envfile)"
  if ! LEGION_LANE_ENV="$envfile" $LANE $CARDS restart > "$OUT/4sh-$a.boot" 2>&1; then
    say "   BOOT-FAIL"; tail -20 "$OUT/4sh-$a.boot" | sed 's/^/   /' | tee -a "$SUM"; return 1
  fi
  for _ in $(seq 1 200); do [ "$(health $port)" = 200 ] && break; sleep 3; done
  [ "$(health $port)" = 200 ] || { say "   NO-HEALTH"; tail -15 "$OUT/4sh-$a.boot" | sed 's/^/   /' | tee -a "$SUM"; return 1; }
  lpath=$(log); lg=$(basename "$lpath"); say "   log=$lg"
  # The account the boot itself keeps. Every `memory plan part="CUDA*"` line, in order: the
  # stage= field on each says the shape, and a shared GPU's row appears once per pipeline position.
  {
    grep -aE "loop share:" "$lpath" | tail -2
    grep -aE "looped core:" "$lpath" | tail -1
    # tracing prints the Display-formatted `part=CUDA0` UNQUOTED and the literal ones quoted.
    grep -aE 'memory plan part="?(CUDA|context|host)' "$lpath" | head -14
    grep -aE "expert cache( layers=| |$)" "$lpath" | tail -2
  } > "$OUT/4sh-$a.plan.txt" 2>&1
  sed 's/^/   /' "$OUT/4sh-$a.plan.txt" | cut -c1-230 | tee -a "$SUM"
  if [ "${PLAN_ONLY:-0}" = 1 ]; then
    $LANE $CARDS stop > /dev/null 2>&1; say "   lane stopped (plan-only)"
    return 0
  fi
  # det x3 - the two arms' digests must be equal (sharing moves no arithmetic). Always, first:
  # it is the cheap gate, and a digest difference ends the arm before any cell is spent.
  DETPORT=$port LB_API_KEY=$KEY python3 det3.py 2>&1 | tail -3 | sed 's/^/   /' | tee -a "$OUT/4sh-$a.det"
  # The deep-window needle: 185K tokens through the cut core. A wrong `s_prev` on the aux2
  # channel breaks the cross-pass mixers' arithmetic, which shows here as a lost vault code.
  if [ "${SKIP_NEEDLE:-0}" != 1 ]; then
    LB_URL="http://127.0.0.1:$port" LB_API_KEY=$KEY AB_MODEL=qwen3.8-flash-next-test \
      timeout ${ARM_NEEDLE_TMO:-2400} python3.11 eval/qualLegion.py needle \
      > "$OUT/4sh-$a.needle" 2>&1
    say "   needle rc=$? $(cat "$OUT/4sh-$a.needle" | tail -1 | cut -c1-140)"
  fi
  if [ "$a" = off ] && [ "${OFF_CELLS:-1}" != 1 ]; then
    # OFF_CELLS=0: the `off` arm's job is the account and the digest; the cells only matter for
    # the arm production would run.
    $LANE $CARDS stop > /dev/null 2>&1; say "   lane stopped (off: account+digest only)"
    return 0
  fi
  # The speed cells: 123K at C1/C2/C4, the same fixture as the q4arms table.
  AGG_URL="http://127.0.0.1:$port" AGG_MODEL=qwen3.8-flash-next-test \
    AGG_OUT=/data/work/legion/aggarm-4sh.jsonl LB_API_KEY=$KEY \
    python3 aggarm.py "4sh-$a" 123000 300 2>&1 | grep -E "^4sh-|agg" | tail -4 | sed 's/^/   /' | tee -a "$SUM"
  # Full window x4, byte-exact: the shape's capacity promise, same edge invariant.
  AB_URL="http://127.0.0.1:$port" LB_URL="http://127.0.0.1:$port" timeout 2400 python3.11 eval/fullwindow.py run --n 4 --gen 512 --total 262144 > "$OUT/4sh-$a.fw" 2>&1
  say "   fw rc=$? $(grep -oE 'FULLWINDOW-PASS [0-9]+/[0-9]+|FAIL[^ ]*' "$OUT/4sh-$a.fw" | head -1)"
  $LANE $CARDS stop > /dev/null 2>&1; say "   lane stopped"
}

: > "$SUM"
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
  | awk -F", " '$1==0||$1==1||$1==3||$1==4 {if ($2+0>200) print $1"="$2"MiB"}')
[ -z "$busy" ] || { say "REFUSED, production cards busy: $busy"; exit 4; }
say "4sh-verify: loop-share on the production 4-card shape (Design B), $(date -Is)"
arm off; arm on

# One table out of the two accounts. CUDA parts are SUMMED over their lines: with two pipeline
# positions on one GPU, the honest per-GPU number is the total across those positions.
# One GPU can hold two pipeline stages now, so the boot prints it twice. Read the rows as VIEWS
# of one device: the weights, KV pool, expert cache and compute room are what THAT STAGE carves
# (sum them), `free_mib` is what the device has left (identical on both rows: take it once), and
# `other` is the row's own unitemized remainder (it swallows the sibling stage's carve, so it is
# meaningless across rows and stays out of the table).
python3.11 - "$OUT" <<'PY' | tee -a /data/work/legion/f5/summary-4sh.txt
import re, sys, pathlib
SUM = ("weights_mib", "kv_vram_mib", "kv_lent_mib", "expert_cache_mib", "compute_mib")
ONCE = ("free_mib",)
def read(name):
    p = pathlib.Path(sys.argv[1]) / f"4sh-{name}.plan.txt"
    if not p.exists():
        return None, None
    t = p.read_text(errors="ignore")
    out, shape = {}, []
    for line in t.splitlines():
        m = re.search(r'part="?(CUDA\d+)"?', line)
        if m:
            st = re.search(r'stage=(\d+)', line)
            shape.append(f"{m.group(1)}:{st.group(1) if st else '?'}")
            for k in SUM:
                v = re.search(rf'{k}=(\d+)', line)
                if v:
                    out[f"{m.group(1)}.{k}"] = out.get(f"{m.group(1)}.{k}", 0) + int(v.group(1))
            for k in ONCE:
                v = re.search(rf'{k}=(\d+)', line)
                if v:
                    out[f"{m.group(1)}.{k}"] = max(out.get(f"{m.group(1)}.{k}", 0), int(v.group(1)))
        elif re.search(r'part="?(host)"?', line):
            for k in SUM + ONCE + ("expert_host_mib",):
                v = re.search(rf'{k}=(\d+)', line)
                if v:
                    out[f"host.{k}"] = int(v.group(1))
        elif re.search(r'expert cache layers=', line):
            for k in ("layers", "slots"):
                v = re.search(rf'{k}=(\d+)', line)
                if v:
                    out[f"cache.{k}"] = int(v.group(1))
    s = re.search(r'loop share: (.*)', t)
    out["note"] = (s.group(1)[:70] + "...") if s else "-"
    return out, shape
off, s_off = read("off"); on, s_on = read("on")
if not off or not on:
    print("  no plans to compare"); raise SystemExit
print("  shape off:", " ".join(s_off))
print("  shape on :", " ".join(s_on))
keys = sorted(set(off) | set(on))
print("  %-28s %12s %12s %10s" % ("account", "share off", "share on", "delta"))
for k in keys:
    a, b = off.get(k), on.get(k)
    if isinstance(a, int) and isinstance(b, int):
        print("  %-28s %12d %12d %+10d" % (k, a, b, b - a))
    elif k == "note":
        print("  %-28s %s | %s" % (k, a, b))
PY
say "4sh-verify done"
