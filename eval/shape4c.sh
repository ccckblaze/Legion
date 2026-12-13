#!/bin/bash
# Follow-up chain: the same shape arms, one band higher. Why C=6 is the point.
#   round wall is ~28 ms and does NOT grow when a group takes a second sequence, so aggregate is
#   (rows per group) x (groups in flight): min-group 1 gives 1 row x ~2.3, min-group 2 gives
#   2 rows x 1.0 - a wash at C=4. With 6 sequences the two shapes stop cancelling:
#   groups_of(6,4,1) = 4 groups of 1-2, groups_of(6,4,2) = 3 groups of 2.
# Arms: m2 = --pipeline-min-group 2, m4 = --pipeline-min-group 4 (whole steps), mirrored order.
cd /data/work/legion || exit 2
mkdir -p f5/shape4c
while ! grep -q "T4 DONE" f5/shape4/bill.txt 2>/dev/null; do sleep 30; done
sleep 40
{
  echo "$(date +%H:%M:%S) W chain3 starting"
  T4_OUT=f5/shape4c T4_BANDS=2,4,6 T4_ARMS="m2 m4 m4 m2" \
  T4_BIN_m2=/data/work/legion/bin-coinit T4_FLAG_m2="--pipeline-min-group 2" \
  T4_BIN_m4=/data/work/legion/bin-coinit T4_FLAG_m4="--pipeline-min-group 4" \
  bash eval/shape4.sh
  echo "$(date +%H:%M:%S) W chain3 exit=$?"
} > f5/shape4c/watch.out 2>&1
