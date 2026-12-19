import json, os, sys, time, urllib.request
URL = os.environ.get("LB_URL", "http://127.0.0.1:8099")
KEY = os.environ.get("LB_API_KEY", "")
def get():
    req = urllib.request.Request(URL + "/v1/stats", headers={"Authorization": "Bearer " + KEY})
    return json.loads(urllib.request.urlopen(req, timeout=10).read().decode())
if __name__ == "__main__":
    secs = float(sys.argv[1]); every = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
    out = open(sys.argv[3], "a")
    t0 = time.time(); n = 0
    while time.time() - t0 < secs:
        try:
            d = get()
            slim = {"t": round(time.time(), 3), "gpus": [
                {"index": g["index"], "sm": g.get("sm_busy_pct"), "mb": g.get("mem_busy_pct"),
                 "links": {l["kind"]: [l.get("tx_bytes"), l.get("rx_bytes"), l.get("legion_rx_bytes")]
                           for l in g.get("links", [])},
                 "mem": [g.get("memory", {}).get("legion_bytes"), g.get("memory", {}).get("legion_seconds")]}
                for g in d.get("gpus", [])]}
            out.write(json.dumps(slim) + "\n"); out.flush(); n += 1
        except Exception as e:
            print("skip", e)
        time.sleep(every)
    print("stats samples", n)
