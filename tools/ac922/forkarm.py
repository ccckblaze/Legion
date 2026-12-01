"""分叉型并发深窗夹具：N 条会话共用一段深前缀，各自带互不相同的尾段。

这是层3条件1（在飞序列的块对同刻到达者是否可见）在生产真实形状上的验证件：
多智能体轮次的真实样子不是 N 条完全相同的 prompt（那是合成上界），而是
N 条共享同一段长系统/历史前缀、各自追加互异内容。

用法: python3 forkarm.py <LABEL> <PORT> [COMMON_TOKENS] [TAIL_TOKENS] [N] [GAP_S]
产物: /data/work/legion/forkarm-<LABEL>.jsonl（逐流），stdout 摘要。
cached_tokens / prefill_seconds 由调用方从引擎日志读（响应 usage 不含 cached_tokens）。

臂间隔离：公共前缀文本由 LABEL 派生，所以换一个 LABEL 就是一批全新内容，
不会命中上一臂留在磁盘冷层里的块。COMMON 必须是 --prefix-cache-interval 的整数倍，
否则分叉点落在两个 save point 之间，续跑点只能回退，收益被稀释。
"""
import json
import os
import sys
import threading
import time
import urllib.request

KEY = os.environ.get("LB_API_KEY", "")
MODEL = "qwen3.8-flash-next-test"
INTERVAL = 8192

LABEL = sys.argv[1]
PORT = int(sys.argv[2])
COMMON = int(sys.argv[3]) if len(sys.argv) > 3 else 131072
TAIL = int(sys.argv[4]) if len(sys.argv) > 4 else 8192
N = int(sys.argv[5]) if len(sys.argv) > 5 else 4
GAP = int(sys.argv[6]) if len(sys.argv) > 6 else 8
OUT = "/data/work/legion/forkarm-%s.jsonl" % LABEL
MAXTOK = int(os.environ.get("FORKARM_MAXTOK", "300"))
ASK = ("\n\nQuestion %s: count down from 90000 in plain digits to %d, one per line."
       % ("{tag}", 90000 - MAXTOK))


def send(prompt, maxtok, tag, tout=3600):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": maxtok, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=body, headers={"Content-Type": "application/json"})
    if KEY:
        req.add_header("Authorization", "Bearer " + KEY)
    t0 = time.time()
    try:
        d = json.loads(urllib.request.urlopen(req, timeout=tout).read())
        u = d.get("usage", {}) or {}
        return dict(tag=tag, sent=t0, wall=time.time() - t0, status="ok",
                    prompt_tokens=u.get("prompt_tokens"),
                    completion_tokens=u.get("completion_tokens"))
    except Exception as exc:
        return dict(tag=tag, sent=t0, wall=time.time() - t0, status="ERR %s" % exc)


def calibrate():
    """实测本机分词器的 chars/token，避免用经验系数造出错了规模的夹具。

    必须量**正文本身**：F1 第一轮用了一句重复短语去校准，得 4.105，而真正的语料里
    数字行更密，实际只有 3.0，于是 131072 的目标做成了 179364。
    """
    probe = ""
    k = 0
    while len(probe) < 9000:
        k += 1
        probe += ("Reference block calib: a multi-agent session corpus on a POWER9 AC922 with four "
                  "Tesla V100-SXM2 cards, NVLink2 and C2C links. "
                  "Line %d records calibration sample %d of node %d, drift %0.3f ppm. " % (k, k * 31, k % 4, k * 0.0137))
    r = send(probe, 1, "calib")
    if r["status"] != "ok" or not r["prompt_tokens"]:
        print("CALIB-FAIL %s" % r["status"], flush=True)
        sys.exit(1)
    return len(probe) / float(r["prompt_tokens"] - 12)


def block(seed, tokens, c2t):
    unit = ("Reference block %s: a multi-agent session corpus on a POWER9 AC922 with four "
            "Tesla V100-SXM2 cards, NVLink2 and C2C links. " % seed)
    out = []
    have = 0
    k = 0
    while have < tokens * c2t:
        k += 1
        out.append(unit + "Line %d records calibration sample %d of node %d, drift %0.3f ppm. "
                   % (k, (k * 31 + int(seed)) % 9973, k % 4, (k * 0.0137 + int(seed)) % 9.87))
        have = sum(len(x) for x in out)
        if k > 200000:
            break
    return "".join(out)[:int(tokens * c2t)]


def main():
    c2t = calibrate()
    common = block(str((sum(ord(c) for c in LABEL) * 7919) % 9973), COMMON, c2t)
    tails = [block(str(((sum(ord(c) for c in LABEL) * 104729) + i * 7919) % 9973), TAIL, c2t)
             for i in range(N)]
    print("%s c2t=%.3f common_tokens~%d chars=%d tail~%d n=%d gap=%ds interval=%d"
          % (LABEL, c2t, COMMON, len(common), TAIL, N, GAP, INTERVAL), flush=True)
    res = {}
    lock = threading.Lock()

    def worker(i):
        tag = "r%d" % i
        r = send(common + tails[i] + ASK.format(tag=tag), MAXTOK, tag)
        r["index"] = i
        with lock:
            res["r%d" % i] = r
            with open(OUT, "a") as f:
                f.write(json.dumps(r) + "\n")

    t_relay = time.time()
    threads = []
    for i in range(N):
        if i:
            time.sleep(GAP)
        th = threading.Thread(target=worker, args=(i,))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    order = sorted(res.values(), key=lambda r: r["sent"])
    for r in order:
        print("%s %s sent=%+.1f wall=%.1f pt=%s ct=%s %s"
              % (LABEL, r["tag"], r["sent"] - t_relay, r["wall"],
                 r.get("prompt_tokens"), r.get("completion_tokens"), r["status"]), flush=True)
    print("%s STORM wall=%.1f s  sum wall=%.1f s  n=%d"
          % (LABEL, max(r["wall"] for r in order) + (order[-1]["sent"] - t_relay),
             sum(r["wall"] for r in order), len(order)), flush=True)


main()
