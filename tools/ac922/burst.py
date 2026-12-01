"""短 prompt 突发夹具：N 条互不相同的短会话同刻到达，量准入形状对 makespan 的影响。
用法: python3 burst.py <LABEL> <N> [PROMPT_TOKENS] [MAXTOK]   # LABEL 派生 seed，臂间互不污染
"""
import json, os, sys, threading, time, urllib.request
KEY = os.environ.get("LB_API_KEY", "")
BASE = "http://127.0.0.1:" + os.environ.get("BURST_PORT", "8090")
MODEL = "qwen3.8-flash-next-test"
LABEL = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 16
PT = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
MAXTOK = int(sys.argv[4]) if len(sys.argv) > 4 else 64
SALT = sum(ord(c) for c in LABEL) * 7919 % 9973
def run(i):
    unit = ("Burst item %d marker %d. Short note for a POWER9 scheduling probe. " % (i * 7919 + 13, SALT))
    body = {"model": MODEL, "messages": [{"role": "user", "content": unit * (PT // 12) +
              " Count down from 90000 in plain digits to %d, one per line." % (90000 - MAXTOK)}],
            "max_tokens": MAXTOK, "temperature": 0}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=1200).read())
        u = d.get("usage", {}) or {}
        return dict(i=i, wall=time.time() - t0, pt=u.get("prompt_tokens"),
                    ct=u.get("completion_tokens"), st="ok")
    except Exception as e:
        return dict(i=i, wall=time.time() - t0, st="ERR %s" % e)
t0 = time.time()
res = [None] * N
th = [threading.Thread(target=(lambda j=j: res.__setitem__(j, run(j)))) for j in range(N)]
for x in th: x.start()
for x in th: x.join()
tot = time.time() - t0
ok = [r for r in res if r["st"] == "ok"]
w = sorted(r["wall"] for r in ok)
print("%s n=%d/%d prompttok=%d maxtok=%d  total_wall=%.1fs  p50=%.1f p90=%.1f max=%.1f  tok_done=%d agg=%.2f tok/s"
      % (LABEL, len(ok), N, PT, MAXTOK, tot, w[len(w)//2], w[int(len(w)*0.9)], w[-1],
         sum(r["ct"] or 0 for r in ok), sum(r["ct"] or 0 for r in ok) / tot))
