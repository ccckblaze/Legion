#!/bin/bash
# async4.sh - the `--long-dataflow-async` pair on the production 4-card shape
# (docs/ac922-nvfp4-loop-ops.md #60.17).  Why it is the first ticket: the flag's own help claims
# bitwise identity ("Same kernels and bytes, same outputs") and names our exact shape ("long
# prompts over 3-4 GPUs"), and #60.16 moved the aggregate question onto the prefill/decode phase
# axis, which is what this mechanism's round-barrier removal acts on.  It has never been measured
# here.
#
# Design notes:
#  - Arms alternate boots (base, async, async, base): this box drifts +-15 % boot to boot, so an
#    arm must not own a boot slot.  One cold pass per boot - a second pass in the same boot is a
#    revive shape, whose prompt is not cold, and cold prefill wall is the ruler here.
#  - Hygiene: the measured boots bind 127.0.0.1:8099, never 8090, so user traffic cannot enter a
#    boot that is being measured.  Production stays down for the window and is restored verbatim.
#  - Gate: `det` x3 per boot (the flag claims bitwise, so cross-arm answer hashes must agree; a
#    mismatch invalidates the arm pair rather than the flag).  No NIAH needed for this ticket.
#  - Archive: every boot goes through eval/parchive.sh (argv + bootenv + bootfacts + raw log).
#
# env: A4_ARMS (default "base async async base"), A4_BANDS (default 2), A4_WIN, A4_DTOK, A4_FORCE=1
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=${LEGION_BIN:-bin-coinit}
OUT=f5/async4; mkdir -p $OUT
# Measurement boots log into their own directory: the production-quiet check tails
# logs/legion-4-*.log, and a measurement boot's own requests must not count as production.
export LEGION_LOGD=${LEGION_LOGD:-/data/work/legion/logs-a4}
mkdir -p "$LEGION_LOGD"
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" lane.env | head -1)
MID=qwen3.8-flash-next-test
PORT=${A4_PORT:-8099}
WIN=${A4_WIN:-262144}; DT=${A4_DTOK:-400}
export AGG_BANDS=${A4_BANDS:-2}
SUM=$OUT/bill.txt; AGG=$OUT/agg.jsonl; : > "$SUM"; : > "$AGG"
say(){ echo "$(date +%H:%M:%S) A4 $*" | tee -a "$SUM"; }
r5(){ bash -c 'cut=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
    awk -v c="$cut" "/request done/ && substr(\$0,1,19) >= c && /completion_tokens=1 / {next} /request done/ && substr(\$0,1,19) >= c {n++} END{print n+0}" "$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)"'; }

[ "${A4_FORCE:-0}" = 1 ] || { say "prod req5m=$(r5)"; [ "$(r5)" != 0 ] && { say "ABORT: production is not quiet (A4_FORCE=1 to pass)"; exit 5; }; }

# The lane holds one measured boot at a time: a second script's `legion-lane.sh 4 restart` takes the
# cards from the first, and the first still runs its handback afterwards, which kills the second
# (docs §60.21 - pass 5 lost a round this way). fd 9 is held for the whole script, and every
# child that can outlive it is started with 9>&- so the lock cannot leak into production.
exec 9>/tmp/legion-lane.lock
flock -n 9 || { say "ABORT: another measurement holds the lane lock"; exit 7; }

boot(){ local tag=$1 delta=$2
  local envf=lane-a4-$tag.env tier=/data/cache/conv-tier-a4-$tag
  rm -rf "$tier"; mkdir -p "$tier"
  grep -v "^export LEGION_PORT=\|^export LEGION_HOST_BIND=\|^export LEGION_BIN=" lane.env > "$envf"
  { echo "export LEGION_PORT=$PORT"; echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_BIN=/data/work/legion/$BIN"; echo "export LEGION_CONV_DISK=$tier"; } >> "$envf"
  say "boot $tag [$delta] bin=$BIN port=$PORT tier=$tier"
  LEGION_ARM="$delta --conv-disk $tier" LEGION_LANE_ENV=/data/work/legion/$envf $LANE 4 restart > "$OUT/$tag.boot" 2>&1 9>&-
  local lg; lg=$(ls -t "$LEGION_LOGD"/legion-4-*.log | head -1)
  local pos; pos=$(wc -l < "$lg")
  for _ in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' || { say "$tag NO-HEALTH"; return 1; }
  say "$tag up log=$(basename $lg)"
  # gate: determinism, three runs, same boot
  export LB_URL=http://127.0.0.1:$PORT PROBE_BASE=http://127.0.0.1:$PORT LB_API_KEY=$KEY
  cd eval
  for k in 1 2 3; do timeout 900 python3.11 -u qualLegion.py det 2>&1 | tail -1 | sed "s/^/${tag}_DET$k /" >> ../$OUT/det.txt; done
  cd ..
  # ruler: one cold pass, deep band
  export AGG_URL=http://127.0.0.1:$PORT AGG_MODEL=$MID AGG_OUT="$AGG" AGG_SEED=20261208 AGG_HEADROOM=1200
  python3.11 eval/aggarm8.py "a4-$tag" "$WIN" "$DT" >> "$SUM" 2>&1 || say "$tag agg ERR"
  curl -s -m 5 -H "Authorization: Bearer $KEY" http://127.0.0.1:$PORT/metrics \
    | grep -E "^legion_engine_(wall|running|waiting)" | tr '\n' ' ' | sed "s/^/$tag metrics /" >> "$OUT/counters.txt"
  echo >> "$OUT/counters.txt"
  sed -n "$((pos+1)),\$p" "$lg" > "$OUT/$tag.seg.log"
  grep -a "decode window formation\|expert cache lent\|conv tier: " "$OUT/$tag.seg.log" | tail -40 >> "$OUT/$tag.bill.txt"
  PARCHIVE_PID=$(pgrep -f "serve.*--port $PORT" | head -1) $LANE 4 status >/dev/null 2>&1
  PARCHIVE_PID=$(pgrep -f "serve.*--port $PORT" | head -1) bash eval/parchive.sh "a4-$tag" "/data/work/legion/$envf" "$PORT" >> "$OUT/archive.txt" 2>&1
  say "$tag archived"
}

i=0
SEEN=""
for spec in ${A4_ARMS:-"base: async:--long-dataflow-async async:--long-dataflow-async base:"}; do
  i=$((i+1)); tag="${spec%%:*}$i"; delta="${spec#*:}"
  case " $SEEN " in *" $tag "*) say "ABORT: arm tag $tag is not unique"; exit 8;; esac
  SEEN="$SEEN $tag"
  boot "$tag" "$delta" || say "$tag BOOT-FAIL"
  $LANE 4 stop >/dev/null 2>&1 9>&-; sleep 10
done

python3.11 - "$AGG" "$OUT" <<'PY' | tee -a "$SUM"
import json, os, re, sys, glob, statistics
agg = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
print("== fixture rows (cold prefill wall is the ruler; `revive` means the pass was not cold)")
for r in agg:
    print("  %-22s %s wall=%.1fs toks=%d ptok=%s ttft=%s" % (
        r["label"], r["arm"], r["wall"], r["toks"], r["ptok"], r.get("ttft")))

# #60.18(3): a deep cold prefill's rate is the QUOTIENT of two measured engine counters, so a
# ticket that moves one of them must be read on both.  tok/s = prefill_model_gb_s / (MB per token):
#   MB/token = prefill_model_gb / prompt_tokens * 1e3 -- weight bytes streamed per token; it rises
#            when the expert cache is squeezed by what is already resident, so it is the
#            scheduling/capacity term.
#   GB/s     = prefill_model_gb_s -- the achieved streaming rate, the bandwidth term.
# Reporting only the quotient hides which of the two a flag actually bought.
print("== cold deep requests per boot (prompt_tokens>=32768, cached<=1024)")
print("   %-14s %3s %9s %11s %10s" % ("arm", "n", "tok/s", "MB/token", "GB/s"))
by = {}
for p in sorted(glob.glob(os.path.join(sys.argv[2], "*.seg.log"))):
    tag = os.path.basename(p).split(".")[0]
    rows = []
    for ln in open(p, errors="replace"):
        if "request done" not in ln: continue
        d = dict(re.findall(r"(\w+)=([0-9.]+)", ln))
        pt = float(d.get("prompt_tokens", 0)); ca = float(d.get("cached_tokens", 0))
        pf = float(d.get("prefill_seconds", 0)); gb = float(d.get("prefill_model_gb", 0))
        gbs = float(d.get("prefill_model_gb_s", 0))
        if pt >= 32768 and ca <= 1024 and pf > 0 and gbs > 0:
            rows.append((pt / pf, gb / pt * 1e3, gbs))
    if rows:
        by[tag] = rows
        med = [statistics.median(c) for c in zip(*rows)]
        print("   %-14s %3d %9.0f %11.2f %10.1f" % (tag, len(rows), med[0], med[1], med[2]))

# group by the arm name, not by a substring: a third arm must not fall into "base".
groups = {}
for tag, v in by.items():
    groups.setdefault(re.sub(r"\d+$", "", tag), []).extend(v)
arms = list(groups)
if len(arms) >= 2:
    b = [statistics.median(c) for c in zip(*groups[arms[0]])]
    print("== vs %s (median cold prefill rate; the two factors are what the flag moved)" % arms[0])
    for a in arms[1:]:
        m = [statistics.median(c) for c in zip(*groups[a])]
        print("   %-10s tok/s %6.0f -> %6.0f (%+.1f %%) | MB/token %6.2f -> %6.2f (%+.1f %%) | GB/s %5.1f -> %5.1f (%+.1f %%)" % (
            a, b[0], m[0], 100*(m[0]-b[0])/b[0], b[1], m[1], 100*(m[1]-b[1])/b[1],
            b[2], m[2], 100*(m[2]-b[2])/b[2]))
else:
    print("  (need >=2 arms present:", arms, ")")
PY
grep -h "det_same" $OUT/det.txt | sed "s/^/  /" >> "$SUM"

env -u LEGION_LOGD bash eval/wprod.sh restore >> "$OUT/restore" 2>&1 9>&-
say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"
say DONE
