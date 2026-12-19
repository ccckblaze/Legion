#!/bin/bash
# pipeoracle-old - the same mg1 pipelined probe on the PRE-FIX binary (bin-share.new):
# its digest is the "stale channel" reference. New(mg1)==old(mg1) would say the fix moved
# no numbers; new(mg1)!=old(mg1) with the whole-step arm (mg4) in between says the pipelined
# round now computes what the hand-offs compute. `LEGION_DEBUG_STEP_TIMING=3` prints every
# decode window's formation, so the arm proves pipelined rounds actually ran.
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh
OUT=f5; SUM=$OUT/summary-pipeoracle-old.txt; : > "$SUM"
KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
say "== boot mg1 pre-fix (bin-share.new, port 8097)"
{ echo "export LEGION_DEBUG_STEP_TIMING=3"; cat eval/lane-4sh-oracle.env; } > /tmp/lane-oracle-old.env
LEGION_LANE_ENV=/tmp/lane-oracle-old.env PIPE_MIN_GROUP=1 $LANE 4 restart > "$OUT/oracle-old.boot" 2>&1 \
  || { say "BOOT-FAIL"; tail -15 "$OUT/oracle-old.boot" | sed 's/^/   /' | tee -a "$SUM"; exit 5; }
for _ in $(seq 1 200); do [ "$(curl -s -m 8 -o /dev/null -w '%{http_code}' http://127.0.0.1:8097/health)" = 200 ] && break; sleep 3; done
lg=$(ls -t logs/legion-4-*.log | head -1)
grep -aE "looped core" "$lg" | tail -1 | cut -c1-140 | sed 's/^/   /' | tee -a "$SUM"
PIPE_PORT=8097 LB_API_KEY=$KEY timeout 900 python3 eval/pipeprobe.py old1 2>&1 | sed 's/^/   /' | tee -a "$OUT/oracle-old.probe" | tee -a "$SUM"
grep -aE "decode window formation" "$lg" | tail -2 | cut -c1-220 | sed 's/^/   form /' | tee -a "$SUM"
$LANE 4 stop > /dev/null 2>&1
say "oracle-old done"
