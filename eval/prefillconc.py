"""Is cold prefill capacity per request or global? Serial versus concurrent, same engine, same sizes.

If two back-to-back cold prompts cost the same in total whether run one after the other or at the
same time, the prefill pipeline is a single global resource: arrivals cannot be sped up by admission
tricks, only by making the pipeline itself faster.  If concurrency wins, the mixed-shape band is
leaving cold work on the table, and the lever is shaping (how many prompts are in flight).

Each send uses text that has never been sent before (seed from the clock plus run offset plus index),
because a repeated prompt is a cache hit, not a prefill.  Sizes default to 16384 tokens.

usage: prefillconc.py [TOKENS]     env LB_URL, LB_API_KEY, LB_MODEL, PC_REPS (2), PC_CONC (2)
"""

import json
import os
import random
import statistics
import sys
import threading
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8096").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
REPS = int(os.environ.get("PC_REPS", "2"))
CONC = int(os.environ.get("PC_CONC", "2"))
BASE = int(time.time()) % 200000

UNIT = ("The reservoir at Keskiden discharges through three sluices, each fitted with a "
        "twin-leaf gate whose bearing load is rated by the county engineer every spring. ")


def blob(seed, chars):
    rnd = random.Random(seed)
    out, have, i = [], 0, 0
    while have < chars:
        piece = "seq %d block %d word %d: the %s" % (seed, i, rnd.randrange(1 << 30), UNIT)
        out.append(piece)
        have += len(piece)
        i += 1
    return "".join(out)[:chars]


def send(text):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}],
                       "max_tokens": 1, "stream": False}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    return d["usage"]["prompt_tokens"], time.time() - t0, d.get("timings", {}).get("prompt_ms", 0)


def calibrate():
    p_short, _, _ = send("hi")
    p_long, _, _ = send(blob(900001 + BASE, 40000))
    return p_short, 40000.0 / (p_long - p_short)


def main():
    tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 16384
    tpl, cpt = calibrate()
    chars = int((tokens - tpl) * cpt)
    sys.stderr.write("template=%d chars/token=%.4f base=%d -> ~%d tokens/req\n" % (tpl, cpt, BASE, tokens))

    # serial: one request at a time
    ser = []
    for i in range(REPS):
        p, w, pm = send(blob(BASE + 100 + i, chars))
        ser.append((p, w, pm))
        print("serial   N=%6d wall=%6.2f s prompt_ms=%6.0f tok/s=%5.0f" % (p, w, pm, p / (pm / 1e3)))
        sys.stdout.flush()
    ser_wall = sum(x[1] for x in ser)
    ser_tok = sum(x[0] for x in ser)
    print("serial   total: %d tokens in %.1f s = %.0f tok/s\n" % (ser_tok, ser_wall, ser_tok / ser_wall))

    # concurrent: CONC requests in flight, REPS rounds
    for rep in range(REPS):
        res = []
        lock = threading.Lock()
        t0 = time.time()

        def worker(k):
            out = send(blob(BASE + 1000 + rep * 100 + k, chars))
            with lock:
                res.append(out)

        ths = [threading.Thread(target=worker, args=(k,)) for k in range(CONC)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        wall = time.time() - t0
        tot = sum(x[0] for x in res)
        per = [x[1] for x in res]
        print("concurrent r%d: %d tokens in %.1f s = %.0f tok/s   per-request wall %s"
              % (rep, tot, wall, tot / wall, ["%.1f" % x for x in sorted(per)]))
        sys.stdout.flush()
        if rep == 0:
            c_tot, c_wall = tot, wall
        else:
            c_tot += tot
            c_wall += wall
    print("\nverdict: serial %.0f tok/s vs concurrent %.0f tok/s at CONC=%d -> %s"
          % (ser_tok / ser_wall, c_tot / c_wall, CONC,
             "the pipeline is one global resource (no gain from in-flight overlap)"
             if c_tot / c_wall < 1.25 * ser_tok / ser_wall else "overlap pays, shaping has room"))


main()
