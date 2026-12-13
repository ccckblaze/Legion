import json, sys, statistics as st
rows=[json.loads(l) for l in open(sys.argv[1])]
def gv(s,name):
    out={}
    for k,v in s.items():
        if k.startswith("gpu|%s|"%name): out[k.rsplit('gpu="',1)[1].rstrip('"')]=v
    return out
def kb(s,ph,kd):
    for k,v in s.items():
        if k.startswith("engine|model_kind_bytes|") and ('phase="%s"'%ph) in k and ('kind="%s"'%kd) in k: return v
    return 0.0
gpus=None; meas=[]; req=[]; util=[]
for a,b in zip(rows,rows[1:]):
    dt=b["t"]-a["t"]
    if dt<=0: continue
    ra,rb=gv(a["s"],"nvlink_rx_bytes"),gv(b["s"],"nvlink_rx_bytes")
    if not rb: continue
    if gpus is None: gpus=sorted(rb)
    per=[max(0.0,rb[k]-ra.get(k,0))/dt/1e9 for k in gpus]
    r=sum(max(0.0,kb(b["s"],ph,kd)-kb(a["s"],ph,kd)) for ph in ("prefill","decode","draft")
          for kd in ("staged","experts_host","kv_host"))/dt/1e9
    ua,ub=gv(a["s"],"utilization"),gv(b["s"],"utilization")
    u=[ub.get(k,0) for k in gpus] if ub else []
    if sum(per)>60:  # storm-active windows
        meas.append(per); req.append(r); util.append(u)
print("active windows:",len(meas))
flat=[x for w in meas for x in w]
print("per-GPU rx GB/s: p50 %.1f p90 %.1f max %.1f | aggregate mean %.1f"%(
    st.median(flat), sorted(flat)[int(len(flat)*0.9)], max(flat),
    sum(sum(w) for w in meas)/len(meas)))
print("required GB/s (engine accounting): mean %.1f"% (sum(req)/len(req)))
print("measured/required overall: %.3f"%(sum(sum(w) for w in meas)/sum(req)))
if any(util):
    fu=[x for w in util for x in w if x]
    print("gpu utilization %%: p50 %.0f p90 %.0f max %.0f (n=%d)"%(st.median(fu),sorted(fu)[int(len(fu)*0.9)],max(fu),len(fu)))
# roofline table values actually exported
for k,v in rows[-1][1]["s"].items():
    if "roofline" in k: print("  ",k,"=",v)
