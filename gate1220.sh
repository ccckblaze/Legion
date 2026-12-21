#!/bin/bash
# bit-parity control arm: re-run det on 1221 lane, swap the 2-card lane to bin-1220, run det+divprobe, compare vs b1221.
set -u
KEY=sk-lm-yV9kn5x2:dOoZ2z9WRL8F3K4mjZvP
EV=/data/work/ac922-strata-nvfp4/ac922/eval
OUT=/data/work/legion-1221
LANE=/data/work/legion/legion-lane.sh
export STRATA_API_KEY=$KEY SB_MODEL=qwen3.8-flash-next-test

echo "== step1: det on 1221 lane :8092 (fresh baseline det.out) =="
if ! curl -s -m 5 http://127.0.0.1:8092/health | grep -q '"status":"ok"'; then
  echo "FATAL: 1221 lane :8092 not healthy"; exit 3
fi
SB_URL=http://127.0.0.1:8092 SB_ENG=/dev/null python3.11 $EV/sbench.py det > $OUT/det.out 2>&1
tail -4 $OUT/det.out

echo "== step2: stop 1221 lane, start 1220 arm on same 2-card lane =="
LEGION_LANE_ENV=/data/work/legion/lane-dev-1221.env bash $LANE 2 stop || exit 4
sleep 10
LEGION_LANE_ENV=/data/work/legion/lane-dev-1220p.env bash $LANE 2 start &
LANEBPID=$!
for i in $(seq 1 240); do curl -s -m 5 http://127.0.0.1:8093/health | grep -q '"status":"ok"' && break; sleep 5; done
if ! curl -s -m 5 http://127.0.0.1:8093/health | grep -q '"status":"ok"'; then
  echo "FATAL: 1220 lane :8093 did not come up"; exit 5
fi
curl -s -m 5 http://127.0.0.1:8093/health | head -c 160; echo

echo "== step3: det on 1220 =="
SB_URL=http://127.0.0.1:8093 SB_ENG=/dev/null python3.11 $EV/sbench.py det > $OUT/det-1220.out 2>&1
tail -4 $OUT/det-1220.out

echo "== step4: divprobe on 1220 =="
SB_URL=http://127.0.0.1:8093 SB_ENG=/dev/null python3.11 $EV/divprobe.py b1220 > $OUT/probe-1220.out 2>&1
tail -10 $OUT/probe-1220.out

echo "== step5: compare =="
python3.11 - <<'PY'
import json
def detrows(p):
    hs=[]
    for ln in open(p):
        ln=ln.strip()
        if '"hash"' in ln:
            try: hs.append(json.loads(ln)["hash"])
            except Exception: pass
    return hs
d21=detrows('/data/work/legion-1221/det.out')
d20=detrows('/data/work/legion-1221/det-1220.out')
print("DET b1221:",d21)
print("DET b1220:",d20)
ok21=len(d21)>=3 and len(set(d21[-3:]))==1
ok20=len(d20)>=3 and len(set(d20[-3:]))==1
if ok21 and ok20 and d21[-1]==d20[-1]:
    print("DET-PARITY PASS")
else:
    print("DET-PARITY FAIL/INSUFFICIENT")
def cells(p,tag):
    m={}
    for ln in open(p):
        ln=ln.strip()
        if ln.startswith('{'):
            try:
                r=json.loads(ln)
                if r.get("run")==tag: m[(r["tgt"],r["L"])]=r
            except Exception: pass
    return m
c21=cells('/data/work/legion-1221/probe.out','b1221')
c20=cells('/data/work/legion-1221/probe-1220.out','b1220')
diff=0
for k in sorted(set(c21)&set(c20)):
    same=c21[k]["h"]==c20[k]["h"]
    if not same: diff+=1
    print(f"cell {k} b1221={c21[k]['h']} b1220={c20[k]['h']} {'SAME' if same else 'DIFF'} reused21={c21[k].get('reused')} reused20={c20[k].get('reused')}")
if len(set(c21)&set(c20))==8 and diff==0: print("PROBE-COMPARE PASS (8/8 bitwise)")
else: print(f"PROBE-COMPARE: {len(c21)}/{len(c20)} cells, {diff} diff")
PY
echo "== gate1220 done =="
