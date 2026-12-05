"""Fire cold deep prompts together, then a follow-up on each: the lend-during-refill race.

Why: docs/ac922-nvfp4-residency.md recorded that with `--prefill-staging-reuse` at its default
`true`, a lend landing ~3 s after a restore's refill took stale slot mappings and the copies died
with `cudaMemcpy: invalid argument`; with reuse `false` the same race made `cuMemCreate(staging)`
report out of memory and the arm degraded to unstaged streaming. feb6d2d1 ("a lend during a
restore's refill defers a step instead of stopping it") is in the tree and in bin-shapestat; this
fixture is the attempt to hit the window anyway. Concurrent deep prompts are the strongest form:
each one wants its own lend, and the follow-ups want their evicted prefixes restored underneath.

usage: r5race.py [N]      env LB_URL, LB_API_KEY, LB_MODEL, RR_TOKENS (32768), RR_GAP (2)
"""
import json
import os
import secrets
import sys
import threading
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8099").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
N = int(os.environ.get("RR_N", sys.argv[1] if len(sys.argv) > 1 else "3"))
TOKENS = int(os.environ.get("RR_TOKENS", "32768"))
GAP = float(os.environ.get("RR_GAP", "2"))
SEED = "r" + secrets.token_hex(4)  # unique per invocation of THIS script's first phase
UNIT = ("The commission inspected the outfall weir, the timber coping of the spillway and the "
        "gate gear housing at the north abutment, and recorded the condition of each. ")


def post(text, gen):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": gen, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "x-api-key": KEY, "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=1800))
        t = d.get("timings", {})
        return ("ok", round(time.time() - t0, 1), d["usage"]["prompt_tokens"],
                round(t.get("prompt_per_second", 0), 1))
    except Exception as e:  # an engine that died mid-step answers as a connection error
        return ("ERR " + type(e).__name__ + ":" + str(e)[:90], round(time.time() - t0, 1), 0, 0.0)


def base(i):
    """A cold prompt unique to stream i and to this boot: same text = same prefix = a revive."""
    chars = int(TOKENS * 3.41)
    return "STREAM %s/%d " % (SEED, i) + UNIT * (chars // len(UNIT) + 1)


out = {}


def phase(i):
    txt = base(i)
    out[("cold", i)] = post(txt, 8)
    time.sleep(GAP)
    # The follow-up arrives while the engine is still settling the previous lend's refill: the
    # prefix is cached but its experts were pushed out by the other streams, so it wants both a
    # restore/refill and a fresh lend inside the same window.
    out[("revive", i)] = post(txt + " Summarise the inspection in one line.", 16)


th = [threading.Thread(target=phase, args=(i,)) for i in range(N)]
t0 = time.time()
for t in th:
    t.start()
for t in th:
    t.join()
print("race seed=%s streams=%d tokens=%d gap=%.1f wall=%.1f" % (SEED, N, TOKENS, GAP, time.time() - t0))
for kind in ("cold", "revive"):
    for i in range(N):
        r = out.get((kind, i))
        print("  %-6s %d %s" % (kind, i, r), flush=True)
bad = [k for k, v in out.items() if v[0] != "ok"]
print("race verdict:", "CLEAN" if not bad else "FAILURES %s" % bad)
