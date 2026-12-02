#!/bin/bash
# Does one staging thread per stage buy back the revival memcpy?  AC922 #459.21.
#
# The arm that prices it is not agg4 (which multiplies the window by the entry share, so a 25%
# entry win and a 5% window loss print the same number) but the three engine-side columns
# eval/fw-arms-compare.py now prints: upl_s (the log's own staging seconds), entry (mean queue_ms
# of the rows in a storm) and ov/n (rows that really shared the window).  Accept on
# upl_s <= 6, entry <= 3.5, ov/n >= 0.93, agg4 >= 46.
#
# EA-serial is the control: the refactor moved the same loop into stage_pass(), so it must land on
# AC-holr / BF-base's 38.9-39.0 and 16.6-17.0 s.  If it does not, the arm measured nothing.
# Requires the 4 cards to be free - fw-ladder.sh refuses to boot while an engine is live.
set -u
FW=/data/work/legion-src-tier/eval/fw-ladder.sh
BIN=${BIN:-/data/work/legion/bin-fan}
TIER=${TIER:-/data/cache/conv-tier-fw}
SEED=${SEED:-20261202}
for spec in \
  "EA-serial|" \
  "EB-fan|LEGION_CONV_HYDRATE_FAN=1" \
  "EC-fan1024|LEGION_CONV_HYDRATE_FAN=1 LEGION_CONV_HYDRATE_PIN_MIB=1024"; do
  arm=${spec%%|*}; envv=${spec#*|}
  echo "[$(date -Iseconds)] === $arm env='${envv}' bin=$(basename "$BIN") ==="
  LD_ARM="$arm" LD_CARDS=4 LD_SEQ="4 4 4 1 4" LD_TIER="$TIER" \
    LD_BIN="$BIN" LD_ENV="$envv" CS_SEED="$SEED" bash "$FW" < /dev/null 2>&1 | tail -3
  echo "[$(date -Iseconds)] $arm done=$(cat /data/work/legion/$arm.done 2>/dev/null || echo none)"
done
echo "[$(date -Iseconds)] FAN-SWEEP-FINISHED"
