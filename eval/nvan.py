import json, sys
rows=[json.loads(l) for l in open(sys.argv[1])]
def g(s,pref):
    return {k.split('gpu="')[1].split('"')[0]:v for k,v in s.items() if k.startswith(pref) and 'gpu="' in k}
def eng(s,name,kind=None):
    for k,v in s.items():
        if k.startswith("engine|%s|"%name) and (kind is None or 'kind="%s"'%kind in k): return v
    return 0.0
GPUS=None
print("%8s %7s | %s"%("dt","wall","rx GB/s per gpu   |  required GB/s (staged+eh+kvhost)  ratio"))
agg=[]
for a,b in zip(rows,rows[1:]):
    dt=b["t"]-a["t"]
    if dt<=0: continue
    ra,rb=g(a["s"],"gpu|nvlink_rx_bytes"),g(b["s"],"gpu|nvlink_rx_bytes")
    if not rb: continue
    if GPUS is None: GPUS=sorted(rb)
    per={k:(rb[k]-ra.get(k,0))/dt/1e9 for k in GPUS}
    tot=sum(per.values())
    req=0.0
    for ph,kd in (("prefill","staged"),("prefill","experts_host"),("prefill","kv_host"),("decode","staged"),("decode","experts_host"),("decode","kv_host")):
        req+=max(0.0,(eng(b["s"],"model_kind_bytes",kd+"\",phase=\""+ph) if False else 0.0))
    # the kind series carry phase first in the label set; sum by matching both
    def kb(s,ph,kd):
        for k,v in s.items():
            if k.startswith("engine|model_kind_bytes|") and ('phase="%s"'%ph) in k and ('kind="%s"'%kd) in k: return v
        return 0.0
    req=sum(max(0.0,kb(b["s"],ph,kd)-kb(a["s"],ph,kd))/dt/1e9
            for ph in ("prefill","decode","draft") for kd in ("staged","experts_host","kv_host"))
    agg.append((dt,tot,req))
    print("%8.1f %5ds | %s | measured %.1f  required %.1f  ratio %.2f"%(
        b["t"]-rows[0]["t"],int(b["t"]-rows[0]["t"]),
        " ".join("%.1f"%per[k] for k in GPUS),tot,req,(tot/req if req>1 else float('nan'))))
m=[x for x in agg if x[1]>20]
if m:
    print("\nbusy windows: n=%d  measured mean %.1f GB/s  required mean %.1f GB/s  ratio %.2f"%(
        len(m),sum(x[1] for x in m)/len(m),sum(x[2] for x in m)/len(m),sum(x[1] for x in m)/max(1e-9,sum(x[2] for x in m))))
