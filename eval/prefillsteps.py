"""Prefill cost as a function of prompt size, sampled across the micro-chunk boundary.

Purpose: decide whether a tail chunk (the part of a prompt that does not fill `--long-pipeline-micro`)
pays the same per-chunk cost as a full chunk, or only its own marginal compute.  That one question
decides the `--long-micro-even` ticket: a step in the curve at the boundary means meat, a straight
line means the ticket is dead.

Two models are fitted on the same samples:
  linear    t = a + m*N                    (tail pays marginal only)
  chunked   t = a + m*N + F*ceil(N/chunk)  (tail pays a whole chunk sweep)
`F` is reported with the residual of the fit; F near zero with no residual improvement means the
chunked model buys nothing and the ticket closes.

Token counts are exact: the script calibrates chars/token and the chat-template overhead against the
server's own tokenizer, then iterates each level to the target prompt_tokens.

usage: prefillsteps.py [N1 N2 ...]
  env  LB_URL (default http://127.0.0.1:8096), LB_API_KEY, LB_MODEL, PS_REPS (2), PS_CHUNK (2048)
"""

import json
import os
import random
import statistics
import sys
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8096").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
REPS = int(os.environ.get("PS_REPS", "2"))
CHUNK = int(os.environ.get("PS_CHUNK", "2048"))
SEED = int(os.environ.get("PS_SEED", "0"))   # extra offset; the base below is what keeps runs apart
BASE = int(time.time()) % 200000                   # text must never repeat across runs: a repeat is a cache hit, not a prefill

UNIT = (
    "The reservoir at Keskiden discharges through three sluices, each fitted with a "
    "twin-leaf gate whose bearing load is rated by the county engineer every spring. "
)


def blob(seed, chars):
    """Text unique in every block, so the radix cache cannot serve any of it."""
    rnd = random.Random(seed)
    out = []
    have = 0
    i = 0
    while have < chars:
        piece = "seq %d block %d word %d: the %s" % (seed, i, rnd.randrange(1 << 30), UNIT)
        out.append(piece)
        have += len(piece)
        i += 1
    return "".join(out)[:chars]


def one(text):
    """One non-streaming completion of a single token; returns (prompt_tokens, wall)."""
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}],
                       "max_tokens": 1, "stream": False}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    return d["usage"]["prompt_tokens"], time.time() - t0



def timed(text):
    """One non-streaming single-token completion; returns (prompt_tokens, wall, timings)."""
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}],
                       "max_tokens": 1, "stream": False}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    return d["usage"]["prompt_tokens"], time.time() - t0, d.get("timings", {})


def main():
    # Calibrate on a throwaway seed that is never sent again, so no measured level is cache-warm.
    p_short, _ = one("hi")
    p_long, _ = one(blob(900001 + BASE + SEED, 40000))
    cpt = 40000.0 / (p_long - p_short)
    tpl = p_short
    sys.stderr.write("template=%d tokens  chars/token=%.4f  base_seed=%d\n" % (tpl, cpt, BASE + SEED * 1000))

    targets = [int(x) for x in sys.argv[1:]] or [8192, 9216, 10240, 10304, 12288, 12352]
    rows = []
    for i, n in enumerate(targets):
        # one send per level, fresh text every time: a re-send would be warm and lie
        chars = int((n - tpl) * cpt)
        p, t, tm = timed(blob(BASE + SEED * 1000 + i, chars))
        rows.append((p, t, tm))
        print("N=%7d chunks=%2d wall=%6.2f s prompt_ms=%7.0f tok/s=%6.0f" % (
            p, -(-p // CHUNK), t, tm.get("prompt_ms", 0), p / (tm.get("prompt_ms", t * 1e3) / 1e3)))
        sys.stdout.flush()
        time.sleep(float(os.environ.get("PS_GAP", "1")))

    ns = [r[0] for r in rows]
    ts = [r[1] for r in rows]
    if len(rows) >= 3:
        mx, my = statistics.mean(ns), statistics.mean(ts)
        m = sum((x - mx) * (y - my) for x, y in zip(ns, ts)) / sum((x - mx) ** 2 for x in ns)
        a = my - m * mx
        rms_lin = (sum((y - (a + m * x)) ** 2 for x, y in zip(ns, ts)) / len(ns)) ** 0.5
        best = min(((sum((y - (a + m * x) - f * (-(-x // CHUNK))) ** 2
                         for x, y in zip(ns, ts)) / len(ns)) ** 0.5, f)
                   for f in [i * 0.05 for i in range(0, 61)])
        print("\nlinear   t = %.3f + %.4f ms/tok x N   (%.0f tok/s)   resid RMS %.3f s"
              % (a, m * 1e3, 1 / m, rms_lin))
        print("chunked  same m + F x ceil(N/%d), best F = %.2f s   resid RMS %.3f s"
              % (CHUNK, best[1], best[0]))
    for i in range(len(rows) - 1):
        if -(-rows[i + 1][0] // CHUNK) != -(-rows[i][0] // CHUNK):
            marg = (rows[i + 1][0] - rows[i][0]) * m if len(rows) >= 3 else 0.0
            print("boundary step %d -> %d tokens: measured %+.2f s, marginal-only predicts %+.2f s"
                  % (rows[i][0], rows[i + 1][0], rows[i + 1][1] - rows[i][1], marg))


main()
