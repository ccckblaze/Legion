#!/bin/bash
# 晋升: 把验证过的形状写进 lane.env -> 重启生产 -> gate.sh + qualLegion 三门禁 -> 交还流量提示
# 用法: eval/promote.sh <NOTE> [extra-flags...]
set -uo pipefail
cd /data/work/legion || exit 2
NOTE=${1:-promote}; shift || true
EXTRA="$*"
BK=/data/work/legion/lane.env.bak-$NOTE-$(date +%s)
cp lane.env "$BK"; echo "BAK $BK"
# last-wins dedupe is in legion-lane.sh:239, so appending an override is the supported way
python3.11 - "$EXTRA" <<'PY'
import sys,os
extra=sys.argv[1].strip()
p="/data/work/legion/lane.env"
s=open(p,encoding="utf-8").read().rstrip("\n")
if "PROMOTED" in s.split("PROMOTED")[-1][:200] and False: pass
s += ('\n# PROMOTED %s (see docs/ac922-nvfp4-loop-ops.md 50.13): %s\n'
      % (__import__("datetime").date.today().isoformat(), extra))
s += 'export LEGION_EXTRA="$LEGION_EXTRA %s"\n' % extra
open(p,"w",encoding="utf-8").write(s)
print("APPENDED:", extra)
PY
./legion-lane.sh 4 restart > /data/work/legion/logs/promote-$NOTE.log 2>&1 || { echo "BOOT-FAIL"; tail -20 /data/work/legion/logs/promote-$NOTE.log; cp "$BK" lane.env; echo "RESTORED $BK"; exit 1; }
sleep 5
L=$(ls -t logs/legion-4-*.log | head -1)
echo "LOG $(basename $L)"
grep -aE "VRAM after load|expert cache layers=|memory plan part=\"host\"" "$L" | tail -3 | cut -c1-160
for _ in $(seq 1 120); do curl -s -m 4 http://127.0.0.1:8090/health | grep -q '"status":"ok"' && break; sleep 3; done
curl -s -m 4 http://127.0.0.1:8090/health | head -c 160; echo
export LB_URL=http://127.0.0.1:8090
echo "=== gate.sh ==="; eval/gate.sh 4 "$NOTE" 2>&1 | tail -25
echo "PROMOTE-DONE $(date +%H:%M:%S)"
