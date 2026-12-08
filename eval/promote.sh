#!/bin/bash
# 晋升: 把验证过的形状写进 lane.env -> 重启生产 -> gate.sh + qualLegion 三门禁 -> 交还流量提示
# 用法: eval/promote.sh <NOTE> [extra-flags...]   (env levers: PROMOTE_ENV='export A=1;export B=1')
set -uo pipefail
cd /data/work/legion || exit 2
NOTE=${1:-promote}; shift || true
EXTRA="$*"
BK=/data/work/legion/lane.env.bak-$NOTE-$(date +%s)
cp lane.env "$BK"; echo "BAK $BK"
# last-wins dedupe is in legion-lane.sh:239, so appending an override is the supported way
python3.11 - "$EXTRA" "${PROMOTE_ENV:-}" <<'PY'
import sys,os
extra=sys.argv[1].strip()
envs=sys.argv[2].strip()
p="/data/work/legion/lane.env"
s=open(p,encoding="utf-8").read().rstrip("\n")
if "PROMOTED" in s.split("PROMOTED")[-1][:200] and False: pass
s += ('\n# PROMOTED %s (see docs/ac922-nvfp4-loop-ops.md 50.13): %s\n'
      % (__import__("datetime").date.today().isoformat(), (extra + " " + envs).strip()))
s += 'export LEGION_EXTRA="$LEGION_EXTRA %s"\n' % extra
for line in (l.strip() for l in envs.replace(";", "\n").splitlines()):
    if line:
        s += line.rstrip() + "\n"
open(p,"w",encoding="utf-8").write(s)
print("APPENDED:", extra, "|", envs)
PY
./legion-lane.sh 4 restart > /data/work/legion/logs/promote-$NOTE.log 2>&1 || { echo "BOOT-FAIL"; tail -20 /data/work/legion/logs/promote-$NOTE.log; cp "$BK" lane.env; echo "RESTORED $BK"; exit 1; }
sleep 5
L=$(ls -t logs/legion-4-*.log | head -1)
echo "LOG $(basename $L)"
grep -aE "VRAM after load|expert cache layers=|memory plan part=\"host\"" "$L" | tail -3 | cut -c1-160
# The gate proves the shape it can see; an env lever that did not reach the process is invisible to it.
BPID=$(pgrep -f "serve.*--port 8090" | head -1)
echo "WIRING fused_env=$(tr '\0' '\n' < /proc/$BPID/environ | grep -oE 'LEGION_NVFP4_(STAGE|FUSED|CACHE)=[01]' | tr '\n' ',') fused_op=$(grep -ac 'expert fused' "$L") argv_extra=$(tr '\0' '\n' < /proc/$BPID/environ | grep -c 'long-dataflow-async')"
for _ in $(seq 1 120); do curl -s -m 4 http://127.0.0.1:8090/health | grep -q '"status":"ok"' && break; sleep 3; done
curl -s -m 4 http://127.0.0.1:8090/health | head -c 160; echo
export LB_URL=http://127.0.0.1:8090
echo "=== gate.sh ==="; eval/gate.sh 4 "$NOTE" 2>&1 | tail -25
echo "PROMOTE-DONE $(date +%H:%M:%S)"
