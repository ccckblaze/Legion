#!/bin/bash
# Run a command once another run's marker shows up, so a lane never idles waiting for an operator.
#
#   tools/ac922/run-after.sh /data/work/legion/r5t/summary.txt "r5t done" 6 43200 \
#       'cp -a /data/work/legion/r5t /data/work/legion/r5t-gate; RT_ARMS=u_storm bash eval/r5t.sh'
#
# The archive step matters more than it looks: the arms truncate their own summary at start, so a
# chained run that does not move the previous one's output first destroys the measurement it was
# queued behind. Poll interval and a hard timeout are both required - a wedged predecessor must not
# become a lane that is silently held forever.
set -uo pipefail
FILE=${1:?file}; MARK=${2:?marker}; EVERY=${3:-6}; DEADLINE_S=${4:-7200}; CMD=${5:?command}
END=$(( $(date +%s) + DEADLINE_S ))
while [ "$(date +%s)" -lt "$END" ]; do
  grep -q "$MARK" "$FILE" 2>/dev/null && break
  sleep "$EVERY"
done
grep -q "$MARK" "$FILE" || { echo "run-after: timed out on $MARK"; exit 1; }
echo "run-after: $MARK seen $(date +%T), running the queued command"
cd /data/work/legion || exit 2
bash -c "$CMD"
