#!/usr/bin/env python3
"""Rows-in-window curve at a fixed depth: the rate a decode window holds with n rows in it.

The aggregate of a storm is `rows-in-window x the per-row rate at that overlap`, and today only
the product is measured (39.0 tok/s at 261K x4) while the first factor is read off the wall
(1.86). This fixture settles the second factor, which is the one that says what overlap is worth:

  phase 1  fire n full-window conversations once (gen small) so every one of them is resident -
           the point is that they are ALL in the pool at the same time, not that they are fast;
  phase 2  fire n continuations at once, each extending its own cached prefix by a line, so every
           row's prefill is a prefix hit and all n rows reach the window together;
  report   per-row `decode_tok_s`, the wall, the aggregate, and the overlap actually achieved.

n comes from ROWS (default 1 2 3 4), depth from the first argument. Run it against a lane whose
conversation tier already holds the phase-1 corpora, or it will spend its time prefilling.

usage: rowscurve.py <window> [gen]
env:   LB_URL LB_API_KEY LB_MODEL ROWS CS_SEED RC_SUFFIX
"""
import json
import os
import sys
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coldstorm as cs  # noqa: E402  (the same corpus generator, so arms stay comparable)

URL = os.environ.get("LB_URL", "http://127.0.0.1:8090")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
SUFFIX = os.environ.get("RC_SUFFIX", "")


def fire(i, win, gen, res, phase):
    text = cs.corpus(i, int(win * cs.chars_per_token()))
    if phase == 2:
        # One new line on top of the cached prefix: the prompt is a hit, the row enters decoding.
        text = text + "\nEntry continuation: read the ledger back and answer with one word.\n"
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": gen, "temperature": 0, "stream": False}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": "Bearer " + KEY} if KEY else {})})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=int(os.environ.get("AB_TIMEOUT", "3600"))) as x:
            d = json.loads(x.read().decode())
    except Exception as exc:  # a failed stream is a number, not a crash
        res[i] = {"err": type(exc).__name__, "span": round(time.time() - t0, 1),
                  "ptok": 0, "ctok": 0, "tg": 0.0, "cache": 0}
        return
    u = d.get("usage") or {}
    tm = d.get("timings") or {}
    res[i] = {"ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"),
              "tg": tm.get("predicted_per_second") or 0.0,
              "cache": u.get("prompt_tokens_details", {}).get("cached_tokens") or 0,
              "err": None, "span": round(time.time() - t0, 1)}


def run(n, win, gen):
    res1 = [None] * n
    ths = [threading.Thread(target=fire, args=(i, win, 8, res1, 1)) for i in range(n)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    settled = sum(1 for r in res1 if r and not r["err"])
    time.sleep(2.0)
    res = [None] * n
    ths = [threading.Thread(target=fire, args=(i, win, gen, res, 2)) for i in range(n)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = round(time.time() - t0, 1)
    ok = [r for r in res if r and not r["err"]]
    tgs = [round(r["tg"], 2) for r in ok]
    ctok = sum(r["ctok"] or 0 for r in ok)
    # Overlap actually achieved: summed decode seconds over the wall. n means every row spent
    # its whole decode inside one shared window; 1 means the rows queued past each other.
    overlap = round(sum((r["ctok"] or 0) / r["tg"] for r in ok if r["tg"] > 0) / wall, 2) if wall else 0
    cache = sum(r["cache"] or 0 for r in ok)
    return {"n": n, "win": win, "gen": gen, "settled": settled, "wall": wall,
            "agg": round(ctok / wall, 1) if wall else 0.0, "tg_all": sorted(tgs),
            "overlap": overlap, "cache_pct": round(100.0 * cache / max(1, sum(r["ptok"] or 0 for r in ok)), 1),
            "ptok_all": [r["ptok"] for r in ok], "errs": n - len(ok)}


def main():
    win = int(sys.argv[1]) if len(sys.argv) > 1 else 261000
    gen = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    rows = [int(v) for v in os.environ.get("ROWS", "1 2 3 4").split()]
    tag = os.environ.get("RC_TAG", "rowscurve")
    for n in rows:
        out = run(n, win, gen)
        out["tag"] = "%s-n%d" % (tag, n)
        print(json.dumps(out), flush=True)
        with open("/data/work/legion/logs/rowscurve-%s.jsonl" % tag, "a") as f:
            f.write(json.dumps(out) + "\n")
        time.sleep(3.0)


if __name__ == "__main__":
    main()
