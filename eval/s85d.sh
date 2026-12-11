#!/bin/bash
# s85d.sh - is a cold 262K prefill reproducible across boots at all?
#
# Gates A and B each read one pair ("cold", then "revive after a restart"): the old binary's answer
# moved, the new one's did not. That is evidence only if the cold answer is a function of the prompt
# and not of the boot. So: two cold runs, same binary, tier directory emptied between them.
#
#   COLD-COLD-SAME   -> the gates stand as written (a moved answer is the tier's doing).
#   COLD-COLD-DIFFERS-> single-run text comparisons are worthless on this line; the gates get read
#                       off the counters (blobs_ok, hydrated blocks) and every quality claim needs
#                       the paired design the perf arms already use.
#
# Nothing here prints model text: digests, integers, seconds.
cd /data/work/legion || exit 2
export PORT=8099 LEGION_HOST_BIND=127.0.0.1 AB_URL=http://127.0.0.1:$PORT LEGION_PORT=$PORT
export FW_CALIB_CACHE=/data/work/legion/f5/fw-calib.json
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export LEGION_ARM="--conv-disk /data/cache/conv-tier-s85d"
sed -i "s|^export LEGION_BIN=.*|export LEGION_BIN=/data/work/legion/bin-pkey|" lane.env.dev
for r in 1 2; do
  rm -rf /data/cache/conv-tier-s85d
  bash legion-lane.sh 4 restart > f6/d$r.boot.log 2>&1 || { echo "BOOT-FAIL d$r"; tail -4 f6/d$r.boot.log; exit 1; }
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok && break; sleep 5; done
  L=$(ls -t logs/legion-4-*.log | head -1)
  echo "BOOT d$r cold run $r on $PORT log=$L $(date -Is)"
  RV_OUT=/data/work/legion/f6/revive-d$r.json python3.11 eval/revivetext.py cold 2>&1 | tee -a f6/revive.log
done
python3.11 - <<'PY'
import json
a = json.load(open("/data/work/legion/f6/revive-d1.json"))
b = json.load(open("/data/work/legion/f6/revive-d2.json"))
print("COLD-COLD-%s d1=%s/%ss d2=%s/%ss" % ("SAME" if a["sha"] == b["sha"] else "DIFFERS",
      a["sha"], a["ttft"], b["sha"], b["ttft"]))
PY
echo "S85D-DONE $(date -Is)"
