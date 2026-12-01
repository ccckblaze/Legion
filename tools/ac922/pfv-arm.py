"""层3条件1判别：一条深 prompt 仍在 prefill 时，同内容重入能否看见它的块。
用法: python3 pfv-arm.py <LABEL> <PORT> [window_tokens] [gap_seconds]
只发两条同内容请求；cached/秒数由调用方从引擎日志读。
"""
import json, os, sys, threading, time, urllib.request

KEY = os.environ.get("LB_API_KEY", "")
MODEL = "qwen3.8-flash-next-test"
LABEL = sys.argv[1]
PORT = int(sys.argv[2])
WIN = int(sys.argv[3]) if len(sys.argv) > 3 else 110000
GAP = int(sys.argv[4]) if len(sys.argv) > 4 else 25
CPT = max(int(WIN * 3.6), 1000)


def make(seed):
    unit = ("Session marker %s. The following block is reference material for a multi-agent "
            "benchmark on a POWER9 machine with four Tesla V100 cards. " % seed)
    out = []
    have = 0
    k = 0
    while have < CPT:
        k += 1
        out.append(unit + "Line %d records calibration sample %d of node %d with drift %0.3f ppm. "
                   % (k, (k * 31 + int(seed)) % 9973, k % 4, (k * 0.0137 + int(seed)) % 9.87))
        have = sum(len(x) for x in out)
        if k > 60000:
            break
    return "".join(out)[:CPT]


def post(prompt, tag, res):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": 8, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT, data=body,
                                 headers={"Content-Type": "application/json"})
    if KEY:
        req.add_header("Authorization", "Bearer " + KEY)
    t0 = time.time()
    try:
        urllib.request.urlopen(req, timeout=3600).read()
        res[tag] = (t0, time.time(), "ok")
    except Exception as exc:
        res[tag] = (t0, time.time(), "ERR %s" % exc)


def main():
    prompt = make(str((sum(ord(c) for c in LABEL) * 7919) % 9973))
    print("%s window~%d chars=%d gap=%ds" % (LABEL, WIN, len(prompt), GAP), flush=True)
    res = {}
    a = threading.Thread(target=post, args=(prompt, "first", res))
    a.start()
    t_relay = time.time()
    time.sleep(GAP)
    b = threading.Thread(target=post, args=(prompt, "second", res))
    b.start()
    a.join()
    b.join()
    for k in ("first", "second"):
        t0, t1, st = res[k]
        print("%s %s sent=%.1f wall=%.1f %s" % (LABEL, k, t0 - t_relay, t1 - t0, st), flush=True)


main()
