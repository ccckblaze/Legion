"""形状臂: 暖 N 条独立前缀 -> C1/C2/C4 并发解码 + per-arm 字节差分(dense 摊薄系数).
用法: python3 aggarm.py <LABEL> [window] [decode]
环境变量: AGG_URL / AGG_MODEL 指端口与模型名(默认 8090 与现网模型), AGG_OUT 指台账(默认 /data/work/legion/aggarm.jsonl).
"""
import json, os, re, sys, threading, time, urllib.request
KEY=os.environ.get("LB_API_KEY","")
BASE=os.environ.get("AGG_URL","http://127.0.0.1:8090"); MODEL=os.environ.get("AGG_MODEL","qwen3.8-flash-next-test")
OUT=os.environ.get("AGG_OUT","/data/work/legion/aggarm.jsonl")
LABEL=sys.argv[1]; WIN=int(sys.argv[2]) if len(sys.argv)>2 else 60000
DTOK=int(sys.argv[3]) if len(sys.argv)>3 else 400
CPT=WIN*3.6; N=4

def metrics():
    req=urllib.request.Request(BASE+"/metrics",headers={"Authorization":"Bearer "+KEY})
    with urllib.request.urlopen(req,timeout=10) as f: txt=f.read().decode()
    out={}
    for m in re.finditer(r'^legion_engine_(model_bytes|model_seconds|model_kind_bytes)\{([^}]*)\} (\S+)$',txt,re.M):
        out[(m.group(1),m.group(2))]=float(m.group(3))
    return out
TAG=abs(hash(LABEL))%100000   # 每臂独立内容: 保证冷灌驻留形, 不与上一臂的 conv-tier 复活形混账
def make(i):
    seed=1000+i*137+TAG
    unit=("Session marker %d. Reference block for a multi-agent benchmark on a POWER9 machine "
          "with four Tesla V100 cards. "%seed)
    out=[]; have=0; k=0
    while have<CPT:
        k+=1
        out.append(unit+"Line %d holds calibration sample %d of node %d at drift %0.3f ppm. "%(
            k,(k*31+seed)%9973,k%4,(k*0.0137+seed)%9.87))
        have=sum(len(x) for x in out)
    return "".join(out)[:int(CPT)]+("\n\nQuestion %d: count down from 90000 in plain digits to "
                                    "%d, one per line."%(seed,90000-DTOK))
def stream(prompt,maxtok,tout=3000):
    body=json.dumps({"model":MODEL,"messages":[{"role":"user","content":prompt}],
                     "max_tokens":maxtok,"temperature":0,"stream":True}).encode()
    req=urllib.request.Request(BASE+"/v1/chat/completions",data=body,headers={
        "Content-Type":"application/json","Authorization":"Bearer "+KEY})
    t0=time.time(); t1=None; t2=None; n=0
    with urllib.request.urlopen(req,timeout=tout) as f:
        for line in f:
            if not line.startswith(b"data:"): continue
            try: d=json.loads(line[5:].decode())
            except Exception: continue
            dl=((d.get("choices") or [{}])[0].get("delta") or {})
            if len(dl.get("content") or "")+len(dl.get("reasoning_content") or ""):
                t2=time.time()
                if t1 is None: t1=t2
                n+=1
    return t0,t1,t2,n
def arm(prompts,n):
    a=metrics(); res=[None]*n
    def w(j): res[j]=stream(prompts[j],DTOK)
    th=[threading.Thread(target=w,args=(j,)) for j in range(n)]
    t0=time.time()
    for t in th: t.start()
    for t in th: t.join()
    b=metrics(); dt=time.time()-t0
    kinds={}
    for (m,lab),v in b.items():
        if m!="model_kind_bytes": continue
        d=dict(re.findall(r'(\w+)="([^"]*)"',lab))
        if d.get("phase")!="decode": continue
        kinds[d.get("kind")]=kinds.get(d.get("kind"),0)+(v-a.get((m,lab),0.0))
    toks=sum(r[3] for r in res) or 1
    tot=sum(kinds.values()) or 1
    out={"arm":"C%d"%n,"wall":dt,"toks":toks,
         "gb_per_token":{k:round(v/toks/1e9,3) for k,v in kinds.items()},
         "dense_share":round(100*kinds.get("dense",0)/tot,1),
         "bytes_per_token_gb":round((b.get(("model_bytes",'phase="decode"'),0)-a.get(("model_bytes",'phase="decode"'),0))/toks/1e9,3),
         "dev_rate":round((b.get(("model_bytes",'phase="decode"'),0)-a.get(("model_bytes",'phase="decode"'),0))/1e9/
                          max(b.get(("model_seconds",'phase="decode"'),0)-a.get(("model_seconds",'phase="decode"'),0),.001),1),
         "per_stream":[round(r[3]/max((r[2] or r[1] or r[0])-r[1],.001),2) if r[1] else None for r in res],
         "ttft":[round((r[1]-r[0]),2) if r[1] else None for r in res]}
    out["agg_tg"]=round(sum(x for x in out["per_stream"] if x),2)
    print("%s C%d: agg %6.2f tok/s | per-stream %s | GB/token %.2f (dense %.0f%%) | dev %5.1f GB/s | ttft %s"%(
        LABEL,n,out["agg_tg"],out["per_stream"],out["bytes_per_token_gb"],out["dense_share"],out["dev_rate"],out["ttft"]),flush=True)
    with open(OUT,"a") as fh: fh.write(json.dumps(dict(label=LABEL,**out))+"\n")
    time.sleep(2)
    return out
prompts=[make(i) for i in range(N)]
print("%s: warming %d x %d tokens"%(LABEL,N,WIN),flush=True)
for i,p in enumerate(prompts):
    r=stream(p,1)
    print("   warm%d %.1fs (%.0f tok/s)"%(i,(r[2] or r[0])-r[0],WIN/max((r[2] or r[0])-r[0],.001)),flush=True)
for n in (1,2,4):
    arm(prompts,n)
