#!/bin/bash
# Chain 4: the missing baseline. Chain 3 ran m2/m4 at C6 but not mg1 (lane's live value), so the
# C6 numbers have nothing to be read against. Two bse legs, band 6 only, same box discipline.
cd /data/work/legion || exit 2
mkdir -p f5/shape4d
while ! grep -q "T4 DONE" f5/shape4c/bill.txt 2>/dev/null; do sleep 30; done
sleep 60
{
  echo "$(date +%H:%M:%S) W chain4 starting"
  T4_OUT=f5/shape4d T4_BANDS=6 T4_ARMS="bse bse" \
  T4_BIN_bse=/data/work/legion/bin-coinit T4_FLAG_bse="" \
  bash eval/shape4.sh
  echo "$(date +%H:%M:%S) W chain4 exit=$?"
} > f5/shape4d/watch.out 2>&1
