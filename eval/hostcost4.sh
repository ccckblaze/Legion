#!/bin/bash
# hostcost4.sh - one 4-card boot that answers "where does the host time of a deep prompt step go",
# with the engine's own read-only counters: --prompt-step-stats (one line per prompt step >= 1024
# tokens: graph build / plan / inputs / launch / GPU wait / outputs / build-ahead, plus the kernel's
# direct reclaim, compaction stalls and major faults) and --stage-graph-stats (builds, captures,
# runs, check time; #858).  Both are documented as "no effect on what runs", so this boot is a
# measurement, not an arm: no quality gate needed, and it is the ruler for docs #60.16(7)/#60.17.
#
# Hygiene: binds 127.0.0.1:$HC_PORT (default 8097), never 8090.  Aborts unless production has had
# no `request done` for 5 min.  Hands the lane back at the end.
# env: HC_ARMS (default "stats:--prompt-step-stats+--stage-graph-stats"; "+" = a space), HC_WIN, HC_DTOK, HC_FORCE=1
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
BIN=${LEGION_BIN:-bin-coinit}
OUT=f5/hc; mkdir -p $OUT
export LEGION_LOGD=${LEGION_LOGD:-/data/work/legion/logs-hc}
mkdir -p "$LEGION_LOGD"
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" lane.env | head -1)
MID=qwen3.8-flash-next-test
PORT=${HC_PORT:-8097}
WIN=${HC_WIN:-262144}; DT=${HC_DTOK:-400}
export AGG_BANDS=${HC_BANDS:-1}
SUM=$OUT/bill.txt; : > "$SUM"
say(){ echo "$(date +%H:%M:%S) HC $*" | tee -a "$SUM"; }
r5(){ bash -c 'cut=$(date -u -d "-5 minutes" +%Y-%m-%dT%H:%M:%S)
    awk -v c="$cut" "/request done/ && substr(\$0,1,19) >= c {n++} END{print n+0}" "$(ls -t /data/work/legion/logs/legion-4-*.log | head -1)"'; }
[ "${HC_FORCE:-0}" = 1 ] || { say "prod req5m=$(r5)"; [ "$(r5)" != 0 ] && { say "ABORT: production is not quiet"; exit 5; }; }

for spec in ${HC_ARMS:-"stats:--prompt-step-stats+--stage-graph-stats"}; do
  tag="${spec%%:*}"; delta="$(printf "%s" "${spec#*:}" | tr "+" " ")"
  envf=/data/work/legion/lane-hc-$tag.env; tier=/data/cache/conv-tier-hc-$tag
  rm -rf "$tier"; mkdir -p "$tier"
  grep -v "^export LEGION_PORT=\|^export LEGION_HOST_BIND=\|^export LEGION_BIN=" lane.env > "$envf"
  { echo "export LEGION_PORT=$PORT"; echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_BIN=/data/work/legion/$BIN"; } >> "$envf"
  say "boot $tag [$delta]"
  LEGION_ARM="$delta --conv-disk $tier" LEGION_LANE_ENV="$envf" $LANE 4 restart > "$OUT/$tag.boot" 2>&1
  lg=$(ls -t "$LEGION_LOGD"/legion-4-*.log | head -1); pos=$(wc -l < "$lg")
  for _ in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' || { say "$tag NO-HEALTH"; continue; }
  say "$tag up log=$(basename $lg)"
  export LB_API_KEY=$KEY AGG_URL=http://127.0.0.1:$PORT AGG_MODEL=$MID AGG_OUT=$OUT/agg.jsonl AGG_SEED=20261208 AGG_HEADROOM=1200
  python3.11 eval/aggarm8.py "hc-$tag" "$WIN" "$DT" >> "$SUM" 2>&1 || say "$tag agg ERR"
  seg="$OUT/$tag.seg.log"; sed -n "$((pos+1)),\$p" "$lg" > "$seg"
  for k in "prompt step" "stage graph" "group step graph built" "expert cache lent"; do
      printf "%-26s %s lines\n" "$k" "$(grep -ac "$k" "$seg")" | tee -a "$SUM"
  done
  grep -a "prompt step" "$seg" | tail -40 > "$OUT/$tag.promptsteps.txt"
  grep -aE "stage graph|graph stats" "$seg" | tail -20 > "$OUT/$tag.graphstats.txt"
  PARCHIVE_PID=$(pgrep -f "serve.*--port $PORT" | head -1) bash eval/parchive.sh "hc-$tag" "$envf" "$PORT" >> "$OUT/archive.txt" 2>&1
  LEGION_LANE_ENV="$envf" $LANE 4 stop >/dev/null 2>&1; sleep 10
done

python3.11 - $OUT <<'PY'
import glob, os, re, statistics, sys
OUT = sys.argv[1]
for p in sorted(glob.glob(os.path.join(OUT, "*.promptsteps.txt"))):
    tag = os.path.basename(p).split(".")[0]
    rows = []
    for ln in open(p, errors="replace"):
        d = {k.lower(): float(v) for k, v in re.findall(r"(\w+)=([0-9.]+)", ln)}
        if d:
            rows.append(d)
    if not rows:
        print("== %s: no `prompt step` lines (flag not compiled in, or no step >= 1024 tokens)" % tag)
        continue
    keys = [k for k in rows[0] if k.endswith("_ms") or "ms" == k or k in ("build", "plan", "inputs", "launch", "wait", "outputs")]
    print("== %s: %d prompt steps" % (tag, len(rows)))
    for k in keys[:14]:
        v = [r[k] for r in rows if k in r]
        if len(v) > 2:
            print("   %-18s p50 %9.1f  p90 %9.1f  max %9.1f  share_of_wall %5.1f %%" % (
                k, statistics.median(v), sorted(v)[int(.9*len(v))-1], max(v),
                100 * sum(v) / max(1.0, sum(r.get("total_ms", 0) for r in rows))))
PY
bash eval/wprod.sh restore >> "$OUT/restore" 2>&1
say "handback rc=$? health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8090/health)"
say DONE
