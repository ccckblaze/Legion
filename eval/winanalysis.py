import re,sys,json,collections
# window-split estimator from Legion serve logs (read-only):
# - "decode step timing": per-decode-window step_ms, rows, decode_model_gb
# - "expert cache, last N logged steps": hit_rate, swaps
# - "request done": per-request prefill/decode rates
# Splits a decode window's modeled bytes into (a) VRAM-resident expert+attn work
# (no C2C cost) and (b) host-tier streamed expert bytes = model_gb*(1-hit_share).
# Prints per-band tg, step_ms, and a conservative host-delivery share.
path=sys.argv[1]
steps=[];hits=[];reqs=[]
for line in open(path,errors="ignore"):
    m=re.search(r"decode step timing.*step_ms=([\d.]+)(?:.*rows=(\d+).*decode_model_gb=([\d.]+))?",line)
    if m and "decode_model_gb" in line:
        m2=re.search(r"rows=(\d+).*?decode_model_gb=([\d.]+).*?decode_mem_gb_s=([\d.]+)",line)
        if m2: steps.append((float(m.group(1)),int(m2.group(1)),float(m2.group(2)),float(m2.group(3))))
    m=re.search(r"hit_rate=([\d.]+) swaps=(\d+)",line)
    if m: hits.append((float(m.group(1)),int(m.group(2))))
    m=re.search(r"request done prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+) .*seconds=([\d.]+) prefill_seconds=([\d.]+)(?:.* decode_tok_s=([\d.]+))?",line)
    if m: reqs.append(tuple(float(x) if x else 0 for x in m.groups()))
def band(p):
    for lim in (8192,32768,65536,131072,200000,300000,1100000):
        if p<=lim: return "<=%dK"%(lim//1024)
    return ">1M"
agg=collections.defaultdict(lambda:[0,0.0,0.0,0,0.0])
for p,c,comp,t,pt,dt in reqs:
    b=band(p); a=agg[b]
    a[0]+=1; a[1]+=p; a[2]+=pt; a[3]+=comp; a[4]+=max(t-pt,1e-9)
    if c>0: a[0]  # count cached separately not needed now
print("== per-band request stats (n, pp_tok/s, decode_tok_s, host-hit proxy)")
for b,a in sorted(agg.items(), key=lambda kv: kv[1][0]):
    pp=a[1]/a[2] if a[2] else 0; tg=a[3]/a[4] if a[4] else 0
    print(f"  {b:>7} n={a[0]:3d} prefill={pp:8.1f} tok/s  decode={tg:6.2f} tok/s")
if steps:
    n=len(steps); med=sorted(s[0] for s in steps)[n//2]
    rows=sum(s[1] for s in steps)/n; gb=sum(s[2] for s in steps)/n
    hr=sum(h for h,_ in hits)/len(hits) if hits else None
    print(f"== decode windows: n={n} median_step_ms={med:.2f} avg_rows={rows:.2f} avg_model_gb/step={gb:.3f} avg_hit_rate={hr if hr is None else round(hr,3)}")
    if hr is not None and gb:
        host=gb*(1-hr)
        print(f"  host-streamed expert bytes/step ~= {host:.3f} GB -> at C2C 30 GB/s roof ~= {host/30*1000:.0f} ms of {med:.0f} ms window = {host/30*1000/med*100 if med else 0:.1f}%")
