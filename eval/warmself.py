#!/usr/bin/env python3.11
# warmself.py - is the lane healthy, and do two resident streams actually share a decode window?
#
# Two identical waves of C2 at half window (131K each, warm: prefilled once, then fired twice).
#   determinism : the same prompt in the same boot must give the same answer digest, twice;
#   window share: if the engine batches the pair, agg ~= 2 x the single-stream rate; if it rotates
#                 the window between them, agg stays at ~1 x and one stream runs at full speed
#                 while the other crawls (the per-stream spread is the tell, not the aggregate).
# Prints digests, integers, seconds. No model text.
import hashlib, json, os, statistics, threading, time, urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8099")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("AB_MODEL", "qwen3.8-flash-next-test")
N = int(os.environ.get("WS_N", "2"))
GEN = int(os.environ.get("WS_GEN", "256"))
WIN = int(os.environ.get("WS_WIN", "131072"))
FILL = ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
        "the ledger grows one careful paragraph at a time. ")
SALT = "Warmself marker %d for the AC922 pool-key lane: "


def payload(i):
    body = SALT % i
    while len(body) / 3.262 < (WIN - GEN):
        body += FILL
    return body[: int((WIN - GEN) * 3.262)]


def post(text, out):
    req = urllib.request.Request(
        URL + "/v1/chat/completions",
        data=json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}],
                         "max_tokens": GEN, "temperature": 0, "ignore_eos": True}).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=5400) as x:
            d = json.loads(x.read().decode())
        c = d["choices"][0]
        out.append({"ok": True, "ctok": d["usage"]["completion_tokens"],
                    "ptok": d["usage"].get("prompt_tokens"), "wall": time.time() - t0,
                    "sha": hashlib.sha1((c["message"].get("content") or "").encode()).hexdigest()[:12],
                    "finish": c.get("finish_reason")})
    except Exception as e:
        out.append({"ok": False, "err": type(e).__name__, "wall": time.time() - t0})


def wave(tag):
    outs, ths = [[] for _ in range(N)], []
    t0 = time.time()
    for i in range(N):
        o = []
        ths.append((threading.Thread(target=post, args=(payload(i), o)), o))
    for th, _o in ths:
        th.start()
    for th, _o in ths:
        th.join()
    res = [o[0] if o else None for _th, o in ths]
    good = [r for r in res if r and r.get("ok")]
    span = time.time() - t0
    ctok = sum(r["ctok"] for r in good)
    tgs = [r["ctok"] / r["wall"] for r in good]
    print("WAVE %s n=%d ok=%d span=%.1fs ctok=%s agg_real=%.2f per_stream_tg=%s ratio_vs_best=%.2f digests=%s"
          % (tag, N, len(good), span, [r["ctok"] for r in good], ctok / span,
             ["%.1f" % t for t in tgs],
             (ctok / span) / max(tgs) if tgs else 0.0,
             [r["sha"] for r in good]), flush=True)
    return {"tag": tag, "agg": ctok / span, "tg": tgs, "sha": [r["sha"] for r in good]}


if __name__ == "__main__":
    for i in range(N):            # warm: one prefill per stream, serial, outside the measured wave
        o = []
        post(payload(i), o)
        print("WARM %d ok=%s ptok=%s wall=%.1fs" % (i, o[0].get("ok"), o[0].get("ptok"), o[0].get("wall", 0)), flush=True)
    a = wave("x1")
    b = wave("x2")
    same = a["sha"] == b["sha"]
    med = statistics.median([a["agg"], b["agg"]])
    print("WARMSELF determinism=%s agg_med=%.2f (wave1 %.2f wave2 %.2f) spread=%.2fx"
          % ("SAME" if same else "DIFFERS", med, a["agg"], b["agg"],
             (max(a["tg"] + b["tg"]) / min(a["tg"] + b["tg"])) if (a["tg"] and b["tg"]) else 0.0), flush=True)
