"""混流判据：一条深冷 prefill 正在跑时，短请求的首字被拖到多久。

`--prefill-slots 1` 把深窗串行化（runbook §452.8 实测风暴墙钟 −41%），但它的代价不体现在
同形状负载上（16×3.3K 短突发在 slots=1/4 下 makespan 只差 1.7%），而体现在**混流**：一条
200K 的冷会话能把准入道占住 ~85 s，期间的短请求全部排队。本夹具就是量这件事。

用法: python3 mixarm.py <LABEL> <PORT> [DEEP_TOKENS] [PROBE_GAP_S] [K_SHORT]
  深会话与短探针都用 LABEL 派生的 seed，臂间互不污染对方的块。
"""
import json
import os
import sys
import threading
import time
import urllib.request

KEY = os.environ.get("LB_API_KEY", "")
MODEL = "qwen3.8-flash-next-test"
LABEL = sys.argv[1]
PORT = int(sys.argv[2])
DEEP = int(sys.argv[3]) if len(sys.argv) > 3 else 131072
GAP = int(sys.argv[4]) if len(sys.argv) > 4 else 30
K = int(sys.argv[5]) if len(sys.argv) > 5 else 4
C2T = 2.974


def post(prompt, maxtok, out, tag, t_relay):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": maxtok, "temperature": 0, "stream": True}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=body,
                                 headers={"Content-Type": "application/json"})
    if KEY:
        req.add_header("Authorization", "Bearer " + KEY)
    t0 = time.time()
    t1 = None
    n = 0
    try:
        with urllib.request.urlopen(req, timeout=3600) as f:
            for line in f:
                if not line.startswith(b"data:"):
                    continue
                try:
                    d = json.loads(line[5:].decode())
                except Exception:
                    continue
                dl = (d.get("choices") or [{}])[0].get("delta") or {}
                got = len(dl.get("content") or "") + len(dl.get("reasoning_content") or "")
                if got:
                    if t1 is None:
                        t1 = time.time()
                    n += got
        out[tag] = dict(sent=t0 - t_relay, ttft=(t1 - t0) if t1 else None,
                        wall=time.time() - t0, chars=n, status="ok")
    except Exception as exc:
        out[tag] = dict(sent=t0 - t_relay, ttft=None, wall=time.time() - t0,
                        chars=0, status="ERR %s" % exc)


def corpus(seed, tokens, extra=""):
    unit = ("Deep session %d: reference material for a multi-agent scheduling probe on a "
            "POWER9 AC922 with four Tesla V100-SXM2 cards. " % seed)
    out = []
    have = 0
    k = 0
    while have < tokens * C2T:
        k += 1
        out.append(unit + "Line %d holds sample %d of node %d, drift %0.3f ppm. "
                   % (k, (k * 31 + seed) % 9973, k % 4, (k * 0.0137 + seed) % 9.87))
        have = sum(len(x) for x in out)
        if k > 200000:
            break
    return "".join(out)[:int(tokens * C2T)] + extra


def main():
    base = (sum(ord(c) for c in LABEL) * 7919) % 9973
    deep = corpus(base, DEEP, " Count down from 90000 in plain digits to 89940, one per line.")
    out = {}
    t_relay = time.time()
    th = [threading.Thread(target=post, args=(deep, 60, out, "deep", t_relay))]
    th[0].start()
    time.sleep(GAP)
    shorts = []
    for j in range(K):
        sp = corpus(base + 101 * (j + 1), 3000,
                    " Count down from 90000 in plain digits to 89970, one per line.")
        t = threading.Thread(target=post, args=(sp, 30, out, "short%d" % j, t_relay))
        t.start()
        shorts.append(t)
    for t in shorts:
        t.join()
    th[0].join()
    print("%s deep_chars=%d gap=%ds k=%d" % (LABEL, len(deep), GAP, K), flush=True)
    for tag in sorted(out, key=lambda t: (t != "deep", t)):
        r = out[tag]
        print("%s %-6s sent=%5.1f ttft=%7.2f wall=%7.2f %s"
              % (LABEL, tag, r["sent"], r["ttft"] if r["ttft"] is not None else -1,
                 r["wall"], r["status"]), flush=True)
    ss = [out[t]["ttft"] for t in out if t != "deep" and out[t]["ttft"] is not None]
    if ss:
        print("%s SHORT-TTFT max=%.2f s  mean=%.2f s  DEEP-wall=%.2f s"
              % (LABEL, max(ss), sum(ss) / len(ss), out["deep"]["wall"]), flush=True)


main()
