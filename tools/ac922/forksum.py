"""一条 forkarm 日志的配对量尺：把"客户端真正等到的东西"和一个轮内可比的字节单价算出来。

存在的原因（#454 三轮踩出来的）：
- `prefill_seconds` 是 **TTFT(自准入起)**，不是 prefill 服务时长；多组步里一步的墙钟会同时
  计进该步的每一个请求，所以 **Σpf 跨请求相加会重复计账**，不能当引擎时间用（§9.4 初稿就栽在这）。
- `seconds` 从**准入**起算，不含排队；客户端感知 = `queue_ms + seconds`。
- 轮与轮之间本身有漂移（同配置的对照组：每步 47.1 -> 43.8 GiB，7.6%），
  所以**任何不带同轮对照的读数都不作数**。

用法: python3 forksum.py <LOG> [DEEP_TOKENS_MIN=140000]
"""
import re
import sys

path = sys.argv[1]
lo = int(sys.argv[2]) if len(sys.argv) > 2 else 140000

rows = []
steps = {}
for ln in open(path, errors="replace"):
    if "request done prompt_tokens=" in ln:
        d = dict(re.findall(r"(\w+)=([^\s]+)", ln))
        pt = int(d["prompt_tokens"])
        if pt < lo:
            continue
        q = float(d["queue_ms"]) / 1e3
        pf = float(d.get("prefill_seconds", "nan"))
        tg = float(d.get("decode_tok_s", "nan"))
        rows.append((pt, int(d["cached_tokens"]), q, q + pf, tg))
    elif "step timing" in ln:
        d = dict(re.findall(r"(\w+)=([^\s]+)", ln))
        toks = sum(int(x) for x in re.findall(r"\d+", d["chunk_tokens"]))
        if not toks:
            continue
        g = int(d["groups"])
        b = steps.setdefault(g, [0, 0, 0.0, 0.0])
        b[0] += 1
        b[1] += toks
        b[2] += float(d["step_ms"]) / 1e3
        b[3] += sum(int(x) for x in re.findall(r"\d+", d["stage_mib"])) / 1024.0

if rows:
    pt = sum(r[0] for r in rows)
    ca = sum(r[1] for r in rows)
    print("streams  queue_s   TTFT_s     tg   pt       cached")
    for i, (p, c, q, ttft, tg) in enumerate(rows):
        print("  r%-5d %8.1f %9.1f %6.2f  %-8d %d" % (i, q, ttft, tg, p, c))
    print("reuse = %.1f%%   sum_TTFT = %.1f s   worst_TTFT = %.1f s"
          % (100.0 * ca / pt, sum(r[3] for r in rows), max(r[3] for r in rows)))
else:
    print("no deep streams matched (>=%d prompt tokens)" % lo)

if 2 in steps:
    n, tk, s, gib = steps[2]
    print("two-group steps: n=%d  %.1f GiB/step  %.2f MiB/token  %.3f ms/token"
          % (n, gib / n, gib * 1024.0 / tk, s * 1e3 / tk))
print("label: %s" % path)
