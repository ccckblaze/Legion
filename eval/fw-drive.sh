#!/bin/bash
# Drive the n ladder against an ALREADY BOOTED full-window arm (the boot half of fw-arm.sh
# worked; only the driver died). Same artifacts, same stop-at-first-error rule.
set -u
SRC=/data/work/legion-src-tier
OUT=/data/work/legion
LOGD=/data/work/legion/logs
FW_ARM=${FW_ARM:?}
FW_PORT=${FW_PORT:-8099}
FW_WIN=${FW_WIN:-261000}
FW_NS=${FW_NS:-"1 2 4"}
FW_GEN=${FW_GEN:-128}
FW_CARDS=${FW_CARDS:-4}
KEY=$(grep -m1 '^export LEGION_API_KEY' /data/work/legion/lane.env | cut -d'"' -f2)
LOG=$(ls -t "$LOGD"/legion-"$FW_CARDS"-*.log | head -1)
say() { echo "[$(date -Iseconds)] $*"; }
say "drive arm=$FW_ARM log=$LOG ns='$FW_NS' win=$FW_WIN gen=$FW_GEN"
for n in $FW_NS; do
  say "coldstorm n=$n"
  LB_URL="http://127.0.0.1:$FW_PORT" LB_API_KEY="$KEY" LB_MODEL=qwen3.8-flash-next-test \
    CS_SEED=${CS_SEED:-20261202} timeout 3000 python3 "$SRC/eval/coldstorm.py" \
    "$FW_WIN" "$n" "fw-$FW_ARM-n$n" "$FW_GEN" > "$OUT/fw-$FW_ARM.n$n.out" 2>&1
  tail -3 "$OUT/fw-$FW_ARM.n$n.out"
  say "warns_need=$(grep -c "out of VRAM for a step" "$LOG") fatal=$(grep -c "cudaMemcpy: invalid argument" "$LOG") alive=$(curl -s -m 5 "http://127.0.0.1:$FW_PORT/health" | grep -c '"ok"')"
  if grep -qE '"errs": *[1-9]' "$OUT/fw-$FW_ARM.n$n.out"; then
    say "n=$n had errors - stopping the ladder"
    break
  fi
done
cp "$LOG" "$OUT/fw-$FW_ARM.log"
python3 "$SRC/eval/logband.py" "$OUT/fw-$FW_ARM.log" > "$OUT/fw-$FW_ARM.band" 2>&1
python3 "$SRC/eval/deepprobe.py" "$OUT/fw-$FW_ARM.log" 100000 > "$OUT/fw-$FW_ARM.deep" 2>&1
curl -s -m 5 "http://127.0.0.1:$FW_PORT/health" > "$OUT/fw-$FW_ARM.status" 2>&1
echo ok > "$OUT/fw-$FW_ARM.done"
say "drive finished"
