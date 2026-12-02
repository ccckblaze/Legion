#!/bin/bash
# Is a revival's 256 MB a per-step allowance, and can configuration lift it?  AC922 #459.24.
#
# Three arms move 69,451 blocks in 275 trips, and every trip carried exactly 256 MB - including
# the one with a 4x pinned pool - while the median trip interval equalled that arm's step period
# (71 ms serial, 36 ms fan).  So a revival's wall is trips x step period.  #459.14 measured
# `--conv-disk-hydrate-budget 1024` flat, but against the default 32 MiB pinned buffer, where a
# bigger budget means more groups per pass and one device wait per group; the fan arm raised the
# buffer and left the budget at 256.  The two halves have never been open at the same time.
#
# Read upl_s and the deep revival's span (eval/hydratelog.py), not agg4: the warm entry is the
# admission budget (#459.22), so a revival that gets faster without moving agg4 is still a win
# for the cold and revival-dense shapes.  ED is the arm, EE is its control on this binary.
#
# Needs the 4 cards free: fw-ladder.sh refuses to boot while an engine is live, so stop the lane
# first (legion-lane.sh 4 stop) and restore it after (legion-lane.sh 4 restart).
set -u
FW=/data/work/legion-src-tier/eval/fw-ladder.sh
BIN=${BIN:-/data/work/legion/bin-winstat}
TIER=${TIER:-/data/cache/conv-tier-fw}
SEED=${SEED:-20261202}
# name|env|extra cli flags
for spec in \
  "EE-fanbase|LEGION_CONV_HYDRATE_FAN=1 LEGION_CONV_HYDRATE_PIN_MIB=1024|" \
  "ED-fan-budget|LEGION_CONV_HYDRATE_FAN=1 LEGION_CONV_HYDRATE_PIN_MIB=1024|--conv-disk-hydrate-budget 1024"; do
  arm=${spec%%|*}; rest=${spec#*|}; envv=${rest%%|*}; extrax=${rest#*|}
  echo "[$(date -Iseconds)] === $arm env='${envv}' extra='${extrax}' bin=$(basename "$BIN") ==="
  LD_ARM="$arm" LD_CARDS=4 LD_SEQ="4 4 4 1 4" LD_TIER="$TIER" LD_TIMING=2 \
    LD_BIN="$BIN" LD_ENV="$envv" LD_EXTRA="$extrax" CS_SEED="$SEED" \
    bash "$FW" < /dev/null 2>&1 | tail -3
  echo "[$(date -Iseconds)] $arm ledger:"
  python3 /data/work/legion-src-tier/eval/hydratelog.py "/data/work/legion/$arm.log" 2>&1 | head -4
done
echo "[$(date -Iseconds)] REVIVE-SWEEP-FINISHED"
