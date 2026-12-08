"""满窗容量阶梯: 逐条 put 一条完整窗口行, 每级量 Ck 聚合 tg + 每卡显存谷值.

目的: 生产形 (4 卡, ctx 262144) 的 4 路并发冷入在 decode 步 compute buffer 上 OOM abort
(见 docs §50.10). 盲扫参数不如先把容量账量清: 装得下几条满窗, 每条把每卡剩多少,
tg 随 k 怎么塌.

用法: python3 oombudget.py LABEL [win] [dtok] [nmax]
环境变量: LB_URL / AGG_MODEL / LB_API_KEY / OOM_OUT / AGG_SEED / OOM_GPUS / OOM_LOGDIR
"""
import json, os, re, subprocess, sys, threading, time, urllib.error, urllib.request

KEY = os.environ.get("LB_API_KEY", "")
BASE = os.environ.get("LB_URL", "http://127.0.0.1:8099")
MODEL = os.environ.get("AGG_MODEL", "qwen3.8-flash-next-test")
OUT = os.environ.get("OOM_OUT", "/data/work/legion/f5/oom.jsonl")
SEED = int(os.environ.get("AGG_SEED", "20261208"))
HEADROOM = int(os.environ.get("AGG_HEADROOM", "24"))
LOGDIR = os.environ.get("OOM_LOGDIR", "/data/work/legion/logs")
LABEL = sys.argv[1]
WIN = int(sys.argv[2]) if len(sys.argv) > 2 else 262144
DTOK = int(sys.argv[3]) if len(sys.argv) > 3 else 300
NMAX = int(sys.argv[4]) if len(sys.argv) > 4 else 4
GPUS = [int(x) for x in os.environ.get("OOM_GPUS", "0,1,3,4").split(",")]
PAR = os.environ.get("OOM_PARALLEL", "0") == "1"
TARGET = WIN - DTOK - HEADROOM


def post(body, timeout=9000):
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


def ask(txt, maxtok):
    try:
        r = post({"model": MODEL, "messages": [{"role": "user", "content": txt}],
                  "max_tokens": maxtok, "temperature": 0})
        return r["usage"]["prompt_tokens"], None
    except urllib.error.HTTPError as e:
        return None, "HTTP %d %s" % (e.code, e.read()[:200].decode("utf8", "replace"))
    except Exception as e:
        return None, repr(e)[:200]


def make(i, ratio):
    seed = 1000 + i * 137 + SEED
    want = TARGET * ratio
    txt = body_text(int(want), seed)
    tail = ("\n\nQuestion %d: count down from 90000 in plain digits to %d, one per line."
            % (seed, 90000 - DTOK))
    return txt[:int(want)] + tail


def stream(prompt, maxtok, tout=9000):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": maxtok, "temperature": 0, "stream": True}
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time(); t1 = None; t2 = None; n = 0
    with urllib.request.urlopen(req, timeout=tout) as f:
        for line in f:
            if not line.startswith(b"data:"):
                continue
            try:
                d = json.loads(line[5:].decode())
            except Exception:
                continue
            dl = ((d.get("choices") or [{}])[0].get("delta") or {})
            if len(dl.get("content") or "") + len(dl.get("reasoning_content") or ""):
                t2 = time.time()
                if t1 is None:
                    t1 = t2
                n += 1
    return t0, t1, t2, n


def smi():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total",
                            "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return {}
    d = {}
    for ln in o.strip().splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) >= 3:
            d[int(p[0])] = int(p[1])
    return d


STOP = threading.Event()
SAMPLES = []


def sampler():
    while not STOP.is_set():
        SAMPLES.append((time.time(), smi()))
        time.sleep(1.0)


def window_minimax(t0, t1):
    """每卡在这段窗口内的最低空闲 (MiB)."""
    out = {}
    for _, d in SAMPLES:
        for g, used in d.items():
            if g not in GPUS:
                continue
            free = 16384 - used
            if g not in out or free < out[g]:
                out[g] = free
    return {g: out.get(g) for g in GPUS}


def loglines():
    try:
        f = max([os.path.join(LOGDIR, x) for x in os.listdir(LOGDIR) if x.endswith(".log")],
                key=os.path.getmtime)
    except Exception:
        return ""
    return open(f, "rb").read().decode("utf8", "replace")


def new_log_since(pos):
    txt = loglines()
    return txt[pos:]


def alive():
    try:
        return json.loads(urllib.request.urlopen(BASE + "/health", timeout=5).read()).get("status")
    except Exception:
        return None


def emit(rec):
    rec["label"] = LABEL
    rec["win"] = WIN
    with open(OUT, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print("%s: %s" % (LABEL, json.dumps(rec)), flush=True)


prompts = {}
threading.Thread(target=sampler, daemon=True).start()
print("%s: ladder win=%d dtok=%d nmax=%d gpus=%s" % (LABEL, WIN, DTOK, NMAX, GPUS), flush=True)


def storm(pos, t_start):
    """并行冷灌 NMAX-1 条满窗: 2026-12-08 20:21 崩溃的最小形 ——
    --prefill-slots 2 x --prefill-chunk 4096 <= --max-batch-tokens 8192 => 单步 8192 词元.
    串行进入不崩, 并行进入崩; 判据就是这一条."""
    walls = [None] * NMAX
    ptx = [0] * NMAX
    why = [None] * NMAX

    def w(i):
        txt = make(i, ratio)
        prompts[i] = txt
        t0 = time.time()
        pt, err = ask(txt, 1)
        walls[i] = round(time.time() - t0, 1)
        ptx[i] = pt or 0
        why[i] = err
    th = [threading.Thread(target=w, args=(i,)) for i in range(1, NMAX)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    tail = new_log_since(pos)
    emit({"stage": "storm", "walls": walls[1:], "ptok": ptx[1:],
          "err": [str(x)[:70] if x else None for x in why[1:]],
          "min_free_mib": window_minimax(t_start, time.time()),
          "spill_events": len(re.findall(r"spills into host memory", tail)),
          "oom_events": len(re.findall(r"CUDA error: out of memory|cudaMalloc failed", tail)),
          "alive": alive()})


def measure_k(k):
        res = [None] * k
        def w(j):
            res[j] = stream(prompts[j], DTOK)
        th = [threading.Thread(target=w, args=(j,)) for j in range(k)]
        t0 = time.time()
        for t in th:
            t.start()
        for t in th:
            t.join()
        dt = max(time.time() - t0, .001)
        per = []
        for r in res:
            t0_, t1_, t2_, n = r
            span = max((t2_ or t1_ or t0_) - (t1_ or t0_), .001) if t1_ else 0
            per.append(round(n / span, 2) if t1_ else None)
        toks = sum(r[3] for r in res)
        tail = new_log_since(0)
        emit({"stage": "C%d" % k, "wall": round(dt, 1), "toks": toks, "agg_tg": round(toks / dt, 2),
              "per_stream": per, "ttft": [round(r[1] - r[0], 2) if r[1] else None for r in res],
              "min_free_mib": window_minimax(t0, time.time()),
              "spill_events": len(re.findall(r"spills into host memory", tail)),
              "oom_events": len(re.findall(r"CUDA error: out of memory|cudaMalloc failed", tail)),
              "alive": alive()})

for i in range(NMAX):
    if alive() != "ok":
        emit({"stage": "dead-before-warm%d" % i})
        break
    pos = len(loglines())
    if i == 0:
        # cheap short calibration, then fit the real window on the accepted request
        short = body_text(4000 * 3.2, SEED)
        pt, _ = ask(short, 1)
        ratio = len(short) / float(pt or 1)
        txt = make(0, ratio)
        for _ in range(8):
            t0 = time.time()
            pt, why = ask(txt, 1)
            if pt:
                ratio = len(txt) / float(pt)
                break
            m = re.search(r"prompt is (\d+) tokens", why or "")
            if m:
                r2 = len(txt) / float(m.group(1))
                txt = txt[:max(int(TARGET * r2 * 0.998), 4096)]
                print("   fit %s -> %.4f" % (m.group(0), r2), flush=True)
            else:
                print("   warm0 refused: %s" % why, flush=True)
                break
        prompts[0] = txt
        wall = time.time() - t0
        ptok = pt or 0
        cold = "cold"
    else:
        txt = make(i, ratio)
        prompts[i] = txt
        t0 = time.time()
        pt, why = ask(txt, 1)
        wall = time.time() - t0
        ptok = pt or 0
        cold = "refused:" + str(why)[:60] if pt is None else ("cold" if wall > 120 else "revive")
    tail = new_log_since(pos)
    mm = window_minimax(t0, time.time())
    done = re.findall(r"request done prompt_tokens=(\d+).*?queue_ms=([\d.]+).*?seconds=([\d.]+)"
                      r"(?:.*?cached_tokens=(\d+))?", tail)
    spill = len(re.findall(r"spills into host memory", tail))
    oom = len(re.findall(r"CUDA error: out of memory|cudaMalloc failed", tail))
    emit({"stage": "warm%d" % i, "ptok": ptok, "wall": round(wall, 1), "kind": cold,
          "min_free_mib": mm, "spill_events": spill, "oom_events": oom,
          "alive": alive(), "depth_err_pct": round(100 * abs(ptok - TARGET) / TARGET, 3)})
    if oom or alive() != "ok":
        break

    k = i + 1
    res = [None] * k
    def w(j):
        res[j] = stream(prompts[j], DTOK)
    th = [threading.Thread(target=w, args=(j,)) for j in range(k)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    dt = max(time.time() - t0, .001)
    per = []
    for r in res:
        t0_, t1_, t2_, n = r
        span = max((t2_ or t1_ or t0_) - (t1_ or t0_), .001) if t1_ else 0
        per.append(round(n / span, 2) if t1_ else None)
    toks = sum(r[3] for r in res)
    tail = new_log_since(0)
    emit({"stage": "C%d" % k, "wall": round(dt, 1), "toks": toks, "agg_tg": round(toks / dt, 2),
          "per_stream": per, "ttft": [round(r[1] - r[0], 2) if r[1] else None for r in res],
          "min_free_mib": window_minimax(t0, time.time()),
          "spill_events": len(re.findall(r"spills into host memory", tail)),
          "oom_events": len(re.findall(r"CUDA error: out of memory|cudaMalloc failed", tail)),
          "alive": alive()})
    if alive() != "ok":
        break
    if PAR and i == 0:
        storm(pos, time.time())
        if alive() == "ok":
            measure_k(NMAX)
        break

STOP.set()
print("%s: done" % LABEL, flush=True)
