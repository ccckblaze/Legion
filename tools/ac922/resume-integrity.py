"""深复活完整性门：同一段 131K 会话的第二轮，"从盘上回灌状态"和"从头重算"必须给同一个续写。

存在的原因（#454/#455）：`--prefix-cache-states` 是 saved 状态环（每槽 113 MiB **锁页** RAM）。
抬环会让更多请求走 resume 路径而不是重算路径。如果这两条路径在数值上不等价，环就不只是性能
旋钮而是质量旋钮——必须先量出来，不能靠"det 短题没变"过关（短题根本不触发深复活）。

**为什么门要拿 states=0 作参照，而不是拿 states=4 作参照**（这是上一版设计里的一处错）：
环是"哪些续跑点还留在 RAM"的缓存深度，而**盘上始终留有全部状态**（`conv tier: N states on
disk`），所以对**单条**会话而言，4 和 24 命中的是同一个最深 anchor——两臂走完全相同的路径，
sha 必然相等，门是**瞎的**。要判"回灌 vs 重算"，参照臂必须是**根本不回灌**的那一档：
`--prefix-cache-states 0` 把整条 prefix caching 关掉（`lm.rs:1254` 注释），第二轮只剩重算。
于是两臂唯一差别就是"第二轮的前缀来自哪里"，而 `states=24` 那臂同时覆盖了生产在跑的 4。

形状：第一轮 N 条互不相同的深会话并发冷算（把状态写进 RAM 环 + 盘），等序列释放并落盘；
第二轮同 N 条各追一问。**并发**是为了让环真的被挤（N 条 × 16 个 save point ≫ 环），
这样两臂才会走不同的 eviction 路径。

用法: python3 resume-integrity.py <LABEL> <PORT> [TOKENS=131072] [MAXTOK=64] [N=4] [WAIT=25]
输出: 每条一行 `RI <LABEL> r<i> t1=<sha> c1=<cached> t2=<sha> c2=<cached> pt=<n>`，
      以及 `/data/work/legion/ri-<LABEL>.json`（同 LABEL 两臂互相覆盖，由 shell 改名留存）。

判据：`t1` 两臂恒等（都是冷算，不等则是别的病）；`t2` 两臂恒等 = 回灌路径 bitwise = 环是纯性能旋钮。
有效性自检：参照臂所有 `c2` 必须为 0，实验臂至少一条 `c2 > 0`；否则门没被触发，结论不作数。
"""
import hashlib
import json
import os
import sys
import time
import threading
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import forkarm  # noqa: E402  (label_seeds / block / calibrate share the corpus generator)

KEY = os.environ.get("LB_API_KEY", "")
MODEL = "qwen3.8-flash-next-test"


def sha(*parts):
    h = hashlib.sha256()
    for p in parts:
        h.update((p or "").encode())
        h.update(b"\x00")
    return h.hexdigest()[:16]


def chat(port, messages, maxtok, tout=3600):
    """一问一答，带重试。返回 (content, reasoning, cached_tokens, prompt_tokens, wall)。"""
    body = json.dumps({"model": MODEL, "messages": messages,
                       "max_tokens": maxtok, "temperature": 0}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port,
                                 data=body, headers={"Content-Type": "application/json"})
    if KEY:
        req.add_header("Authorization", "Bearer " + KEY)
    for _ in range(6):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=tout) as x:
                d = json.loads(x.read().decode())
            m = d["choices"][0]["message"]
            u = d.get("usage", {}) or {}
            return (m.get("content") or "", m.get("reasoning_content") or "",
                    (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                    u.get("prompt_tokens"), time.time() - t0)
        except Exception as exc:
            print("retry: %s" % exc, flush=True)
            time.sleep(10)
    raise SystemExit("RI FAIL: no answer")


def wave(port, msgs_list, maxtok):
    """并发发一轮，保持返回顺序与入参一致。"""
    got = [None] * len(msgs_list)

    def run(i):
        got[i] = chat(port, msgs_list[i], maxtok)

    ths = [threading.Thread(target=run, args=(i,)) for i in range(len(msgs_list))]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    return got


def main():
    label = sys.argv[1]
    port = int(sys.argv[2])
    tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 131072
    maxtok = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    n = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    wait = int(sys.argv[6]) if len(sys.argv) > 6 else 25

    forkarm.PORT = port
    forkarm.KEY = KEY
    # 语料规模按本机分词器实测，否则 131072 会做成 179K（forkarm 的第一版坑）。
    c2t = forkarm.calibrate()
    seeds = forkarm.label_seeds("RI-" + label, n)
    bodies = [forkarm.block(str(s), tokens, c2t) for s in seeds]
    print("RI %s c2t=%.3f n=%d bodies_chars=%d probe=%d"
          % (label, c2t, n, sum(len(b) for b in bodies), c2t), flush=True)

    # 第一轮：N 条互不相同的深会话，并发冷算。问句按 index 取不同起点，避免尾段文本互相串台。
    t1 = wave(port, [[{"role": "user",
                       "content": bodies[i] +
                       "\n\nQ1: count down from %d in plain digits, one per line."
                       % (90000 - 1000 * i)}] for i in range(n)], maxtok)
    # writer 线程 2 s 节拍 flush（conv_tier.rs:1030），另加 hydrate 侧可见性延迟与序列释放。
    time.sleep(wait)
    t2 = wave(port, [[{"role": "user", "content": bodies[i] +
                       "\n\nQ1: count down from %d in plain digits, one per line."
                       % (90000 - 1000 * i)},
                      {"role": "assistant", "content": t1[i][0]},
                      {"role": "user", "content": "Q2: count down from %d in plain digits."
                       % (80000 - 1000 * i)}] for i in range(n)], maxtok)

    out = dict(label=label, tokens=tokens, maxtok=maxtok, n=n, wait=wait, probe=c2t,
               t1=[dict(sha=sha(t1[i][0], t1[i][1]), cached=t1[i][2], pt=t1[i][3],
                        wall=round(t1[i][4], 1), content=t1[i][0], reasoning=t1[i][1])
                   for i in range(n)],
               t2=[dict(sha=sha(t2[i][0], t2[i][1]), cached=t2[i][2], pt=t2[i][3],
                        wall=round(t2[i][4], 1), content=t2[i][0], reasoning=t2[i][1])
                   for i in range(n)])
    with open("/data/work/legion/ri-%s.json" % label, "w") as f:
        json.dump(out, f, ensure_ascii=False)
    for i in range(n):
        print("RI %s r%d t1=%s c1=%s t2=%s c2=%s pt2=%s wall2=%.1f"
              % (label, i, out["t1"][i]["sha"], out["t1"][i]["cached"],
                 out["t2"][i]["sha"], out["t2"][i]["cached"], out["t2"][i]["pt"],
                 out["t2"][i]["wall"]), flush=True)


if __name__ == "__main__":
    main()
