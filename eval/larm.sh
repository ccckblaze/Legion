#!/bin/bash
# larm.sh <cards> <tag> "<arm flags>" "<n list>"
# Boot the lane with an arm delta (LEGION_ARM => appended after the production defaults, so the
# last-wins dedupe replaces any base flag it repeats), then run the full-window ladder for n in list.
cd /data/work/legion || exit 2
PORT=${PORT:-8090}; export LEGION_PORT=$PORT
C=${1:-4}; TAG=${2:-arm}; ARM=${3:-}; NS=${4:-"4"}
echo "=== LARM $TAG cards=$C arm=\"$ARM\" n=$NS $(date -Is)"
LEGION_ARM="$ARM" bash legion-lane.sh $C restart > f6/$TAG.boot.log 2>&1 || { echo "BOOT-FAIL"; tail -6 f6/$TAG.boot.log; exit 1; }
for i in $(seq 1 300); do curl -s -m 3 http://127.0.0.1:${PORT:-8090}/health | grep -q ok && break; sleep 5; done
L=$(ls -t logs/legion-$C-*.log | head -1); echo "BOOTLOG $L"
grep -aE "memory plan part=\"host\"|expert cache layers|resident window budget|loop share" "$L" | cut -c1-190
grep -aoE "\-\-kv-cache-tokens [0-9]+ --kv-host-tokens [0-9]+|--resident-window-budget [0-9]+ --starve[a-z_]* [0-9]+" "$L" | tail -2
for N in $NS; do
  bash eval/6cap.sh $N 512 > f6/$TAG-n$N.run.log 2>&1
  echo "--- $TAG n=$N"
  grep -aE "^warm [0-9]+ ok|^FW-RC|FULLWINDOW|peak_mib" f6/$TAG-n$N.run.log | cut -c1-170
  grep -a "request done" "$L" | tail -$((N + 1)) | grep -oE "completion_tokens=[0-9]+|queue_ms=[0-9.]+|prefill_seconds=[0-9.]+|decode_tok_s=[0-9.]+" | paste - - - -
  python3.11 - f6/$TAG-n$N.run.log <<'PY'
import re, sys
t = open(sys.argv[1], errors="ignore").read()
for m in re.finditer(r'\{"all_held_edge.*?\}', t, re.S):
    d = m.group(0)
    vals = {}
    for k in ("sum_tg", "span", "tg", "ttft", "held_edge", "ctok"):
        mm = re.search(r'"%s": (\[[^\]]*\]|[0-9.]+)' % k, d)
        if mm:
            vals[k] = mm.group(1)
            print("   ", k, mm.group(1))
    # sum_tg adds each stream's own rate and lies when the streams never share a window.
    try:
        ctok = eval(vals["ctok"]); span = float(vals["span"])
        print("    agg_real(sum(ctok)/span) %.2f tok/s" % (sum(ctok) / span))
    except Exception:
        pass
PY
done
echo "LARM-DONE $TAG $(date -Is)"
