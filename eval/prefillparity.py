"""Bit-parity probe for a cold-prefill flag: same text, greedy, hash only.

Purpose: check that a prefill-path flag whose docs claim "same kernels and bytes, same outputs"
really is bit-identical.  The prompt is seeded by `PP_SEED` (not by the clock), so two boots see
the same text; run the probe once per arm, each boot with its own throwaway `--conv-disk`, so both
see it cold.  Only a hash is printed -- never the completion itself.

usage: prefillparity.py [N1 N2 ...]
  env  LB_URL, LB_API_KEY, LB_MODEL, PP_SEED (default 777000), PP_TOKENS (default 64)
"""

import hashlib
import json
import os
import random
import sys
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8096").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
SEED = int(os.environ.get("PP_SEED", "777000"))
OUT_TOKENS = int(os.environ.get("PP_TOKENS", "64"))

UNIT = (
    "The reservoir at Keskiden discharges through three sluices, each fitted with a "
    "twin-leaf gate whose bearing load is rated by the county engineer every spring. "
)


def blob(seed, chars):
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


def ask(text, max_tokens):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}],
                       "max_tokens": max_tokens, "temperature": 0, "stream": False}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Authorization": "Bearer " + KEY,
                                          "Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        d = json.loads(r.read())
    return d, time.time() - t0


def main():
    hi, _ = ask("hi", 1)
    cal, _ = ask(blob(SEED + 999999, 40000), 1)
    span = cal["usage"]["prompt_tokens"] - hi["usage"]["prompt_tokens"]
    cpt = 40000.0 / span if span > 0 else 4.0
    tpl = hi["usage"]["prompt_tokens"] - 1
    sys.stderr.write("template=%d tokens  chars/token=%.4f  seed=%d\n" % (tpl, cpt, SEED))

    for i, n in enumerate([int(x) for x in sys.argv[1:]] or [8192]):
        text = blob(SEED + i, int((n - tpl) * cpt))
        d, wall = ask(text, OUT_TOKENS)
        out = d["choices"][0]["message"]["content"] or ""
        det = d["usage"].get("prompt_tokens_details") or {}
        print("N=%7d cached=%5d out_tokens=%3d wall=%6.2f s prefill_ms=%8.0f sha=%s" % (
            d["usage"]["prompt_tokens"], det.get("cached_tokens", 0),
            d["usage"]["completion_tokens"], wall,
            d.get("timings", {}).get("prompt_ms", 0),
            hashlib.sha256(out.encode()).hexdigest()[:16]))
        sys.stdout.flush()


main()
