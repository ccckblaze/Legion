#!/bin/bash
# One shading batch: take the lane, run the arms, hand the lane back whatever happens.
# Same contract as the storm-shape runner: storm-yield.sh refuses to boot while an engine is live
# (LANE-BUSY), so the stop belongs here, and the trap must restore production on any exit path.
# Long arms -> start it detached (setsid + nohup + pidfile), never from an interactive ssh session.
#
# env: SH_ARMS, WIN, WN, WGEN, CLEAN, DELAY
set -u
SRC=${SRC:-/data/work/legion-src-tier}
LANE=/data/work/legion/legion-lane.sh
OUT=/data/work/shade-$(date +%Y%m%d-%H%M%S).log
PIDF=/data/work/shade.pid
echo "runner start $(date -Iseconds) SH_ARMS=${SH_ARMS:-all} -> $OUT" > "$OUT"

handback() {
  echo "handback $(date -Iseconds)" >> "$OUT"
  bash "$LANE" 4 restart >> "$OUT" 2>&1
  echo "handback rc=$? pid=$(bash "$LANE" 4 status 2>/dev/null | head -1) $(date -Iseconds)" >> "$OUT"
  echo "BATCH-DONE $OUT" >> "$OUT"
}
trap handback EXIT

echo $$ > "$PIDF"
echo "lane stop $(date -Iseconds)" >> "$OUT"
bash "$LANE" 4 stop >> "$OUT" 2>&1
sleep 5
if pgrep -f "bin-hol serve" >/dev/null 2>&1; then
  echo "ABORT engine still live after stop" >> "$OUT"; exit 1
fi
cd "$SRC" || exit 1
SH_ARMS="${SH_ARMS:-}" WIN="${WIN:-131000}" WN="${WN:-4}" WGEN="${WGEN:-700}" \
  CLEAN="${CLEAN:-4}" DELAY="${DELAY:-70}" bash eval/shade-arm.sh >> "$OUT" 2>&1
echo "runner arms-done $(date -Iseconds)" >> "$OUT"
