#!/bin/bash
# Run a list of warm full-window ladder arms back to back on one lane, and summarize.
#
# Why: one arm is a boot plus the interleaved storms, and a boot is only ~3-4 minutes once the
# seed corpus is warm in the conv tier, so a config sweep is cheap - but the arms must not overlap
# (fw-ladder.sh takes a lock and owns the cards), and the lane must be free when the sweep starts.
#
# usage: eval/fw-arms.sh <lane-cards> <<EOF
#   ARM_NAME|--extra flag value
#   ...
# EOF
# Each line is `name|extra`, where `extra` is appended to the ladder's LD_EXTRA. Lines starting
# with `#` are skipped. Environment pass-through: LD_SEQ, LD_TIER, LD_BIN, LD_MICRO, CS_SEED.
set -u
CARDS=${1:?usage: fw-arms.sh <lane-cards> <<ARMS}
LADDER=${LADDER:-/data/work/legion/eval/fw-ladder.sh}
OUT=${OUT:-/data/work/legion}
LOG=$OUT/arms-$(date +%Y%m%d-%H%M%S).driver.log
LD_TIER_DEFAULT=${LD_TIER:-/data/cache/conv-tier-fw}
LD_WIN_DEFAULT=${LD_WIN:-261000}
say() { echo "[$(date -Iseconds)] $*"; }

if pgrep -f "[s]erve --model" >/dev/null 2>&1; then
  say "an engine is live on this host; stop the lane first (this sweep owns the cards)"
  exit 3
fi

n=0
while IFS= read -r line; do
  case "$line" in ''|'#'*) continue ;; esac
  name=$(echo "$line" | cut -d'|' -f1)
  extra=$(echo "$line" | cut -d'|' -f2)
  tier=$(echo "$line" | cut -d'|' -f3)
  win=$(echo "$line" | cut -d'|' -f4)
  [ -n "$tier" ] || tier=$LD_TIER_DEFAULT
  [ -n "$win" ] || win=$LD_WIN_DEFAULT
  n=$((n+1))
  if [ "${CS_COLD:-0}" = 1 ] && [ -d "$tier" ] && [ -n "$(ls -A "$tier" 2>/dev/null)" ]; then
    say "arm $name: tier $tier is not empty; a cold arm would revive, refusing"
    break
  fi
  say "=== arm $n $name extra='$extra' tier=$tier win=$win ==="
  LD_ARM="$name" LD_CARDS="$CARDS" LD_EXTRA="$extra" LD_TIER="$tier" LD_WIN="$win" \
    bash "$LADDER" < /dev/null 2>&1 | tail -30
  st=$(cat "$OUT/$name.done" 2>/dev/null || echo none)
  say "arm $name done-state=$st"
  if [ "$st" != ok ]; then
    say "arm $name did not finish clean; stopping the sweep"
    break
  fi
done | tee "$LOG"

say "=== summary ==="
python3 - "$OUT" <<'PY'
import glob, json, os, statistics as st, sys
out = sys.argv[1]
for path in sorted(glob.glob(os.path.join(out, "*.ladder.jsonl"))):
    arm = os.path.basename(path).split(".")[0]
    rows = []
    for line in open(path):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("n") == 4 and r.get("errs", 0) == 0:
            rows.append(r)
    if not rows:
        raise SystemExit(0)
    agg = [r["agg"] for r in rows]
    wall = [r["wall"] for r in rows]
    print("%-12s n4=%d agg_med=%5.2f agg_all=%s wall_med=%5.1f" % (
        arm, len(rows), st.median(agg),
        "/".join("%.1f" % a for a in agg), st.median(wall)))
PY
say "driver log: $LOG"
