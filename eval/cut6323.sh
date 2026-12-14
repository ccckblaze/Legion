#!/bin/bash
# 4->6 card cut on bin-6323 (63.22 hydrate-hold + #414-#417 + P2 telemetry).
# Prereqs checked at run time: GPU2 free (no llama-server), quiet production.
# Rollback: bash cut6323.sh rollback   (restores newest lane.env.bak-4card-6323-* and restarts 4)
cd /data/work/legion || exit 2
if [ "${1:-cut}" = "rollback" ]; then
  B=$(ls -t lane.env.bak-4card-6323-* 2>/dev/null | head -1); [ -n "$B" ] || { echo NO-BACKUP; exit 1; }
  cp "$B" lane.env; echo "ROLLED-BACK from $B"
  bash legion-lane.sh 6 stop >/dev/null 2>&1; sleep 6
  bash legion-lane.sh 4 restart > rollback4.log 2>&1; sleep 3
  curl -s -m 5 http://127.0.0.1:8090/health | head -c 120; echo; exit 0
fi

# candidate scan: promote may rename the binary; sha256 is authoritative, not --version
BIN=""
for cand in /data/work/legion/bin-6323 /data/work/legion/bin-6323.new; do
  [ -x "$cand" ] && BIN="$cand" && break
done
[ -n "$BIN" ] || { echo "NO-BINARY"; exit 1; }
if [ -f "$BIN.sha" ]; then
  want=$(cut -d" " -f1 "$BIN.sha")
  got=$(sha256sum "$BIN" | cut -d" " -f1)
  [ "${got:0:12}" = "${want:0:12}" ] || { echo "BIN SHA MISMATCH want=$want got=$got"; exit 1; }
  echo "BIN $BIN sha ok"
fi

# gate: GPU2 free (the user's tts llama-server holds it until released)
p2=$(nvidia-smi --id=2 --query-compute-apps=pid --format=csv,noheader 2>/dev/null | head -1)
[ -z "$p2" ] || { echo "GPU2 BUSY pid=$p2 ($(ps -o comm= -p "$p2" 2>/dev/null)) - release it first"; exit 1; }
echo "GPU2 free"

# gate: quiet production - no request-done lines in the last 5 min of the live 4-card log
L4=$(ls -t logs/legion-4-*.log | head -1)
cutoff=$(date -u -d "-5 minutes" "+%Y-%m-%dT%H:%M:%S")
n=$(awk -v c="$cutoff" "/request done/ && substr(\$0,1,19) >= c {x++} END{print x+0}" "$L4")
[ "$n" = "0" ] || { echo "PRODUCTION BUSY: $n requests in last 5 min ($L4)"; exit 1; }
echo "production quiet (5 min)"

# note: the 63.22 hold (LEGION_HYDRATE_HOLD_MS=30000) comes with lane.env if the promote ran
# first; a pre-promote six-card boot still gets the correct shape from lane.env.six plus this BIN.
BK=lane.env.bak-4card-6323-$(date +%s)
cp lane.env "$BK"; echo "BACKUP $BK"
grep -q "LEGION_BIN=$BIN" lane.env || {
  { echo "# CUT6-6323 $(date -Is): six-card production on bin-6323 (hydrate-hold + #414-417 + P2 telemetry).";
    echo "# KV geometry (294912/1310720, budget 1581056, kv-host 1638400, tier s88six) is already live in lane.env";
    echo "export LEGION_BIN=$BIN"; } >> lane.env
}

bash legion-lane.sh 4 stop >/dev/null 2>&1; sleep 6
bash legion-lane.sh 6 restart > /tmp/cut6323.log 2>&1 || { echo "LANE6-FAIL"; tail -8 /tmp/cut6323.log; exit 1; }
for i in $(seq 1 300); do
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break
  sleep 5
done
curl -s -m 5 http://127.0.0.1:8090/health | head -c 140; echo

# post-cut bookkeeping: retire the 4-card promote watcher so it cannot double-fire on the
# now-quiet 4-card log after the cut
W=$(pgrep -f "[w]atch6323.sh" | head -1)
[ -z "$W" ] || { kill "$W" 2>/dev/null && echo "watcher $W retired"; }

L6=$(ls -t logs/legion-6-*.log | head -1); echo "BOOTLOG $L6"
grep -aE "memory plan|resident window|expert cache|KV cache:|listening|GEOMETRY|hydrate" "$L6" > 6CARD-6323.bootfacts
grep -a "memory plan" "$L6" | tail -3 | cut -c1-230
echo "CUT6323-DONE $(date -Is)"
