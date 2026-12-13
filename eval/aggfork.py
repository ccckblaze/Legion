"""形状臂 v2: 真满窗 + 跨臂同内容 + 复活形复用.

相对 aggarm.py 的三处修正:
  1. 内容种子稳定 (AGG_SEED, 默认常量) —— aggarm.py 用 hash(label), Python 每进程加盐,
     同一 label 复跑得到不同文本, 于是 A/B 臂之间混进了"异源路由"变量, 且 conv-tier
     永远命中不了. 现在三臂读同 4 条前缀, 差异只剩引擎形.
  2. 按 token 精确灌窗: 先用同族短文标出 chars/token, 再按 target = WIN - DTOK - HEADROOM
     生成, 并用服务端 usage.prompt_tokens 自证 (打印偏差). 旧系数 3.6 使 "131072" 实际 147870,
     262144 直接超 ctx 报 400.
  3. warm 走非流式以取 usage; 解码档 (C1/C2/C4) 仍走流式取 TTFT.

用法: python3 aggarm2.py <LABEL> [window] [decode]
环境变量: AGG_URL / AGG_MODEL / AGG_OUT / LB_API_KEY / AGG_SEED / AGG_HEADROOM
"""
# Added 2026-12-12: `ares` - a digest of each stream's CONTENT (reasoning excluded; hashing is off
# the timed path). Two free ledgers: rep2-vs-rep1 of one geometry says cold-prefill answers equal
# revived answers (tier equivalence on real 400-token generations, not a 1K probe); C1 of arm A vs
# C1 of arm B is the 4-vs-6 split-invariance read on identical seed-derived prompts.
import hashlib
import json, os, re, sys, threading, time, urllib.error, urllib.request, zlib

KEY = os.environ.get("LB_API_KEY", "")
BASE = os.environ.get("AGG_URL", "http://127.0.0.1:8090")
MODEL = os.environ.get("AGG_MODEL", "qwen3.8-flash-next-test")
OUT = os.environ.get("AGG_OUT", "/data/work/legion/aggarm2.jsonl")
SEED = int(os.environ.get("AGG_SEED", "20261208"))
HEADROOM = int(os.environ.get("AGG_HEADROOM", "24"))
LABEL = sys.argv[1]
WIN = int(sys.argv[2]) if len(sys.argv) > 2 else 131072
DTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 400
N = 4
_bands = [int(x) for x in os.environ.get("AGG_BANDS", "1,2,4").split(",")]
N = max(N, max(_bands))  # aggarm8: enough distinct prompts to fill any band asked
TARGET = WIN - DTOK - HEADROOM


def post(body, timeout=3000):
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.load(f)


def unit(i, seed):
    return ("Session marker %d. Reference block for a multi-agent benchmark on a POWER9 "
            "machine with four Tesla V100 cards. Line %d holds calibration sample %d of "
            "node %d at drift %0.3f ppm. " % (seed, i, (i * 31 + seed) % 9973, i % 4,
                                              (i * 0.0137 + seed) % 9.87))


def body_text(have, seed):
    out = []
    k = 0
    while have > 0:
        k += 1
        s = unit(k, seed)
        out.append(s)
        have -= len(s)
    return "".join(out)


def measure(txt):
    """(ptok, None) on success; (None, why) when the engine refuses the length."""
    try:
        r = post({"model": MODEL, "messages": [{"role": "user", "content": txt}],
                  "max_tokens": 1, "temperature": 0}, timeout=9000)
        return r["usage"]["prompt_tokens"], None
    except urllib.error.HTTPError as e:
        return None, "HTTP %d %s" % (e.code, e.read()[:160].decode("utf8", "replace"))
    except Exception as e:
        return None, repr(e)[:160]


def calib():
    """chars/token on this generator, measured SHORT (cheap), then tightened against the
    real limit: long repeats compress differently, so a short probe under-predicts the token
    count and a full-window prompt comes back 400. Fit on one request that must pass."""
    probe = body_text(4000 * 3.2, SEED)
    ptok, why = measure(probe)
    if ptok is None:
        raise SystemExit("calibration refused: " + str(why))
    return len(probe) / float(ptok)


def fit(txt, ratio):
    """Shrink an over-long prompt until the engine accepts it, then report the true ratio.
    A refused request costs ~130 ms (the engine checks the length before prefilling), so the
    search is free; the accepted one doubles as this sequence's prefill."""
    for _ in range(8):
        ptok, why = measure(txt)
        if ptok is not None:
            return txt, ptok, len(txt) / float(ptok)
        # The refusal states the length exactly: "prompt is 263754 tokens, the context is
        # 262144". A rejected request never starts prefilling (~130 ms), so one of them fixes
        # the long-text chars/token, which a short probe gets wrong by 1-2%.
        m = re.search(r"prompt is (\d+) tokens", why or "")
        if m:
            true_ratio = len(txt) / float(m.group(1))
            txt = txt[:max(int(TARGET * true_ratio * 0.998), 4096)]
            print("   fit: %s -> %.4f chars/token, retry at %d chars"
                  % (m.group(0), true_ratio, len(txt)), flush=True)
            continue
        print("   fit try: %d chars refused (%s)" % (len(txt), why), flush=True)
        txt = txt[:max(int(len(txt) * 0.90), 4096)]
        if len(txt) <= 4096:
            raise SystemExit("could not fit the window: " + str(why))
    raise SystemExit("could not fit the window in 8 tries: " + str(why))


# aggfork: the same ruler on the shape an agent round actually has.  aggarm8's four prompts are
# all distinct from the first token, so `cached_tokens` is 0 for every one of them and the reuse
# path (`--admit-prefix-wait-ms`, docs/ac922-prefix-inflight-join.md) never sees a sibling: a
# 0-yield storm on that fixture is a property of the corpus, not of the engine.  Here the four
# prompts share one deep prefix and differ only in their tails, which is what a fan-out round of
# N agents on a shared conversation looks like.
FORK_TAIL = int(os.environ.get("AGG_FORK_TAIL", "16384"))


def make(i, ratio):
    seed = 1000 + i * 137 + SEED
    want = TARGET * ratio
    if FORK_TAIL:
        # One shared body (same seed for every row), then a row-unique tail.
        common = int(want) - FORK_TAIL
        txt = body_text(common, SEED) + body_text(FORK_TAIL, seed)
    else:
        txt = body_text(int(want), seed)
    tail = ("\n\nQuestion %d: count down from 90000 in plain digits to %d, one per line."
            % (seed, 90000 - DTOK))
    return (txt[:int(want)] + tail)


def stream(prompt, maxtok, tout=3000):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": 0, "stream": True}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time(); t1 = None; t2 = None; n = 0; h = hashlib.sha1()
    with urllib.request.urlopen(req, timeout=tout) as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            try:
                d = json.loads(line[5:].decode())
            except Exception:
                continue
            dl = ((d.get("choices") or [{}])[0].get("delta") or {})
            if dl.get("content"):
                h.update(dl["content"].encode())
            # measured 2026-12-12: this template thinks by default and the 400-token answers here
            # are ALL reasoning tokens (content digests came back as sha1 of the empty string), so
            # the digest has to cover reasoning text too - it is equally deterministic.
            if dl.get("reasoning_content"):
                h.update(dl["reasoning_content"].encode())
            if len(dl.get("content") or "") + len(dl.get("reasoning_content") or ""):
                t2 = time.time()
                if t1 is None:
                    t1 = t2
                n += 1
    return t0, t1, t2, n, h.hexdigest()[:10]


def metrics():
    req = urllib.request.Request(BASE + "/metrics", headers={"Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=10) as f:
        txt = f.read().decode()
    out = {}
    for m in re.finditer(r'^legion_engine_(model_bytes|model_seconds|model_kind_bytes)\{([^}]*)\} (\S+)$',
                         txt, re.M):
        out[(m.group(1), m.group(2))] = float(m.group(3))
    return out


RATIO = calib()
print("%s: ratio %.4f chars/token, target prompt %d tok (win %d, decode %d)"
      % (LABEL, RATIO, TARGET, WIN, DTOK), flush=True)
print("%s: corpus fork tail %d tok (%s)"
      % (LABEL, FORK_TAIL, "shared prefix" if FORK_TAIL else "all-distinct"), flush=True)
prompts = [make(i, RATIO) for i in range(N)]
print("%s: warming %d x %d tokens" % (LABEL, N, WIN), flush=True)
ptoks = [0] * N
walls = [0.0] * N
# Fit the first prompt: it fixes the long-text ratio the other three are built with.
prompts[0], ptoks[0], LRATIO = fit(prompts[0], RATIO)
prompts = [prompts[0]] + [make(i, LRATIO) for i in range(1, N)]
print("%s: long ratio %.4f chars/token (short probe %.4f), warm0 ptok=%d"
      % (LABEL, LRATIO, RATIO, ptoks[0]), flush=True)


def warm(i):
    if i == 0:
        walls[0] = 0.0
        return
    t0 = time.time()
    pt, why = measure(prompts[i])
    walls[i] = time.time() - t0
    if pt is None:
        print("   warm%d REFUSED %s" % (i, why), flush=True)
        pt = 0
    ptoks[i] = pt


tw0 = time.time()
th = [threading.Thread(target=warm, args=(i,)) for i in range(N)]
for t in th:
    t.start()
for t in th:
    t.join()
for i in range(N):
    print("   warm%d %.1fs ptok=%d cold=%s"
          % (i, walls[i], ptoks[i], "yes" if walls[i] > 120 else "revive"), flush=True)
print("   warm wall %.1fs (parallel), pp %.0f tok/s aggregate"
      % (time.time() - tw0, sum(ptoks) / max(time.time() - tw0, .001)), flush=True)
dev = max(abs(pt - TARGET) / TARGET for pt in ptoks)
print("%s: depth error %.3f%% (%s)" % (LABEL, 100 * dev, "OK" if dev < 0.005 else "CHECK"), flush=True)

# AGG_BANDS: the concurrency bands to walk. The default is the promotion triple; a pair run adds a
# band only where the resident window budget leaves room for it (524288 -> 2, 1310720 -> 5).
for n in [int(x) for x in os.environ.get("AGG_BANDS", "1,2,4").split(",")]:
    a = metrics()
    res = [None] * n
    def w(j):
        res[j] = stream(prompts[j], DTOK)
    th = [threading.Thread(target=w, args=(j,)) for j in range(n)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    b = metrics()
    dt = time.time() - t0
    kinds = {}
    for (m, lab), v in b.items():
        if m != "model_kind_bytes":
            continue
        d = dict(re.findall(r'(\w+)="([^"]*)"', lab))
        if d.get("phase") != "decode":
            continue
        kinds[d.get("kind")] = kinds.get(d.get("kind"), 0) + (v - a.get((m, lab), 0.0))
    toks = sum(r[3] for r in res) or 1
    tot = sum(kinds.values()) or 1
    dbytes = b.get(("model_bytes", 'phase="decode"'), 0.0) - a.get(("model_bytes", 'phase="decode"'), 0.0)
    dsecs = max(b.get(("model_seconds", 'phase="decode"'), 0.0) - a.get(("model_seconds", 'phase="decode"'), 0.0), .001)
    out = {"arm": "C%d" % n, "wall": dt, "toks": toks, "ptok": ptoks[:n],
           "ares": [r[4] for r in res],
           "gb_per_token": {k: round(v / toks / 1e9, 3) for k, v in kinds.items()},
           "dense_share": round(100 * kinds.get("dense", 0) / tot, 1),
           "bytes_per_token_gb": round(dbytes / toks / 1e9, 3),
           "dev_rate": round(dbytes / 1e9 / dsecs, 1),
           "per_stream": [round(r[3] / max((r[2] or r[1] or r[0]) - r[1], .001), 2) if r[1] else None for r in res],
           "ttft": [round((r[1] - r[0]), 2) if r[1] else None for r in res]}
    out["agg_tg"] = round(sum(x for x in out["per_stream"] if x), 2)
    print("%s C%d: agg %6.2f tok/s | per-stream %s | GB/token %.2f (dense %.0f%%) | dev %5.1f GB/s | ttft %s"
          % (LABEL, n, out["agg_tg"], out["per_stream"], out["bytes_per_token_gb"],
             out["dense_share"], out["dev_rate"], out["ttft"]), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps(dict(label=LABEL, win=WIN, ratio=round(RATIO, 4), **out)) + "\n")
    time.sleep(2)
