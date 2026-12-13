import json, os, re, sys, time, urllib.request
URL=os.environ.get("LB_URL","http://127.0.0.1:8099")
KEY=os.environ.get("LB_API_KEY","")
PAT=re.compile(r'^legion_(gpu|engine)_(\w+)\{([^}]*)\}\s+([\d.eE+-]+)',re.M)
def scrape():
    req=urllib.request.Request(URL+"/metrics",headers={"Authorization":"Bearer "+KEY})
    txt=urllib.request.urlopen(req,timeout=10).read().decode()
    out={}
    WANT=("nvlink_","pcie_","memory_busy_seconds","sm_busy_seconds","sampled_seconds","utilization","gpm_","model_bytes","model_kind_bytes","roofline_","stage_roofline_ratio","requests_in_flight","engine_running","engine_waiting")
    for kind,name,labels,val in PAT.findall(txt):
        if name.startswith(WANT):
            out["%s|%s|%s"%(kind,name,labels)]=float(val)
    return out
if __name__=="__main__":
    secs=float(sys.argv[1]); every=float(sys.argv[2]) if len(sys.argv)>2 else 5.0
    f=open(sys.argv[3] if len(sys.argv)>3 else os.environ.get("NV_OUT","/data/work/legion/f6/nvsamp.jsonl"),"a")
    t0=time.time(); n=0
    while time.time()-t0<secs:
        f.write(json.dumps({"t":round(time.time(),3),"s":scrape()})+"\n"); f.flush(); n+=1
        time.sleep(every)
    print("samples",n)
