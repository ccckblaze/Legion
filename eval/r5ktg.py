"""Lean decode/aggregate ladder: the multi-row window, without tgbase's 4x65K tail.

tgbase.py is the fixture of record, but its d65k_x4 point is a 30-minute arm on two cards and
three arms do not fit in one session. The collapse it is meant to show is already visible at
8K x4 (r5k nvf_s0: tg [2.1, 2.1, 17.0, 18.3] - two rows on the fast path, two riders), so this
ladder keeps the discriminating points and drops the expensive one:

  s2k_x1   one row, short      the per-stream floor
  s8k_x4   four rows, short    the rider pattern (rows spread => the window is not rotating)
  m33k_x2  two rows, ~46K tok  does depth alone cost, with only one neighbour
  (lean)  s2k_x1 + s8k_x4 only - the mini ladder re-run after the refill race

Reports the engine's own pp/tg per row plus aggregate rows/s, exactly like tgbase.
env: LB_URL, LB_API_KEY, LB_MODEL, RT_LADDER (full|lean)
"""
import json
import os
import secrets
import threading
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8099").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
MODE = os.environ.get("RT_LADDER", "full")
LEAN = MODE == "lean"


def one(plen, gen, idx, res):
    pad = "alpha bravo charlie delta echo foxtrot golf hotel india juliet "
    text = "u" + secrets.token_hex(6) + " " + pad * max(1, int(plen / 10.0)) + " Reply with one short sentence. #%d" % idx
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": gen, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY,
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=3600))
    except Exception as e:
        res[idx] = (0, 0, 0.0, 0.0, type(e).__name__)
        return
    t = d.get("timings", {})
    res[idx] = (d["usage"]["prompt_tokens"], t.get("predicted_n", 0),
                round(t.get("prompt_per_second", 0), 1), round(t.get("predicted_per_second", 0), 1), "ok")


def run(tag, plen, gen, par):
    res = {}
    th = [threading.Thread(target=one, args=(plen, gen, i, res)) for i in range(par)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    wall = time.time() - t0
    tgs = sorted(r[3] for r in res.values())
    tot = sum(r[1] for r in res.values())
    print(tag, "pp", sorted(r[2] for r in res.values()), "tg", tgs,
          "agg_rows_s", round(tot / wall, 2), "ptoks", sorted(r[0] for r in res.values()),
          "err", sorted(r[4] for r in res.values()), flush=True)


run("s2k_x1", 2048, 150, 1)
if MODE == "cross":
    # One row at rising depth: the format question is a crossover, not a constant, so the point is
    # where NVFP4 stops paying the dequant and starts collecting on the bytes (r5p: fused NVFP4 wins
    # 32K cold prefill and ~100K round trips, loses 21 % of an isolated 2.9K row's tg).
    for tag, plen in (("c8k", 8192), ("c20k", 20000), ("c33k", 33000), ("c64k", 64000)):
        time.sleep(3)
        run(tag, plen, 150, 1)
else:
    time.sleep(3)
    run("s8k_x4", 8192, 150, 4)
if not LEAN and MODE != "cross":
    time.sleep(3)
    run("m33k_x2", 33000, 150, 2)
