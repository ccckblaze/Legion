#!/bin/bash
# pipeoracle - the pipelined round's loop channels, proved on one binary.
#
# `fill_piped` hands the anchor and the previous pass's exit to the stage after them (#28.7).
# Before the fix a pipelined round read the previous ROUND's values (a stale but deterministic
# error), so the proof is the same boot shape at two window formations, whose digests must agree:
#   PIPE_MIN_GROUP=1: four sequences form four groups -> rounds keep pieces in flight (pipelined).
#   PIPE_MIN_GROUP=4: groups_of(4,4,4)=1 < 2 -> every step is whole (the `hand_off` path, proven
#     by the 4sh arm's digests and needle).
# Greedy digests per stream: equal across the two boots = the pipelined path computes what the
# whole-step path computes.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OUT=f5; SUM=$OUT/summary-pipeoracle.txt; : > "$SUM"
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
for MG in 1 4; do
  say "== boot min_group=$MG (bin-share2.new)"
  PIPE_MIN_GROUP=$MG LEGION_LANE_ENV=/data/work/legion/eval/lane-4sh-oracle.env $LANE 4 restart > "$OUT/pipeoracle-$MG.boot" 2>&1 \
    || { say "BOOT-FAIL"; tail -15 "$OUT/pipeoracle-$MG.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; }
  for _ in $(seq 1 200); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8097/health)" = 200 ] && break; sleep 3; done
  lg=$(ls -t logs/legion-4-*.log | head -1)
  grep -aE "looped core|expert cache layers" "$lg" | tail -2 | cut -c1-160 | sed 's/^/   /' | tee -a "$SUM"
  DETPORT=8097 LB_API_KEY=$KEY timeout 600 python3 det3.py 2>&1 | tail -3 | sed 's/^/   det /' | tee -a "$OUT/pipeoracle-$MG.det" | tee -a "$SUM"
  PIPE_PORT=8097 LB_API_KEY=$KEY timeout 900 python3 eval/pipeprobe.py mg$MG 2>&1 | sed 's/^/   /' | tee -a "$OUT/pipeoracle-$MG.probe" | tee -a "$SUM"
  # One more round of four, beside the first round's contexts still warm: a window where every
  # stage holds sequences from both rounds is the one a stale channel would show.
  PIPE_PORT=8097 LB_API_KEY=$KEY PIPE_GEN=96 timeout 600 python3 eval/pipeprobe.py mg$MG-r2 2>&1 | tail -1 | sed 's/^/   /' | tee -a "$OUT/pipeoracle-$MG.probe2" | tee -a "$SUM"
done
$LANE 4 stop > /dev/null 2>&1
python3.11 - "$OUT" <<'PY' | tee -a /data/work/legion/f5/summary-pipeoracle.txt
import pathlib, re, sys
def line(tag):
    p = pathlib.Path(sys.argv[1]) / f"pipeoracle-{tag}.probe"
    for l in p.read_text().splitlines():
        if " all " in l:  # the combined digest line
            return l.split()[-1]
    return "?"
a, b = line("mg1"), line("mg4")
print("pipelined(mg1) vs whole-step(mg4): %s  =>  %s" % (a, "PIPE-DIGEST-PASS" if a == b and a != "?" else "PIPE-DIGEST-FAIL"))
PY
say "pipeoracle done"
