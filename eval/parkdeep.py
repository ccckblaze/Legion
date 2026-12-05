"""Fill the KV pool with parked deep conversations, so an admission floor can be reproduced off-production.

S66 read production's floor at `kv_blocks_used/total` = 21845/22360 (97.7 %), i.e. the pool already
holds finished conversations' K/V and a new turn has to reclaim before it can place. An idle lane has
~99 % free and cannot show any of it, which is why r5t's first run answered nothing. This sends
`RT_PARK` distinct deep prompts (unique head, so no prefix sharing) with a token answer, and prints
after each one what the pool and the request's cache reuse looked like.

env: LB_URL, LB_API_KEY, LB_MODEL, RT_PARK (default 6), RT_PARK_TOKENS (chars, default 600000),
     RT_MAX_TOKENS (default 8)
"""
import json
import os
import secrets
import time
import urllib.request
import urllib.error

URL = os.environ.get("LB_URL", "http://127.0.0.1:8099").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
N = int(os.environ.get("RT_PARK", "6"))
PLEN = int(os.environ.get("RT_PARK_TOKENS", "600000"))
GEN = int(os.environ.get("RT_MAX_TOKENS", "8"))
PAD = "alpha bravo charlie delta echo foxtrot golf hotel india juliet "


def gauge():
    try:
        req = urllib.request.Request(URL + "/metrics", headers={"x-api-key": KEY})
        u = t = 0.0
        for ln in urllib.request.urlopen(req, timeout=10).read().decode().splitlines():
            if ln.startswith("legion_engine_kv_blocks_used"):
                u = float(ln.split()[-1])
            elif ln.startswith("legion_engine_kv_blocks_total"):
                t = float(ln.split()[-1])
        return "%d/%d (%.1f %%)" % (u, t, 100.0 * u / t) if t else "n/a"
    except Exception as e:
        return "gauge-fail %s" % type(e).__name__


def ask(i, text):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": GEN, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY,
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=3600))
    except urllib.error.HTTPError as exc:
        raise SystemExit("HTTP %d: %s" % (exc.code, exc.read().decode("utf-8", "ignore")[:400]))
    wall = time.time() - t0
    t = d.get("timings", {})
    p = t.get("prompt_n") or t.get("prompt_tokens") or 0
    c = t.get("cached_n") or t.get("prompt_cache_hit_tokens") or 0
    print("  park %-2d prompt %6d cached %6d (%4.1f %%) wall %6.1f s  pool %s"
          % (i, p, c, 100.0 * c / p if p else 0.0, wall, gauge()), flush=True)


for i in range(1, N + 1):
    ask(i, "u" + secrets.token_hex(6) + " " + PAD * max(1, int(PLEN / len(PAD))))
print("parked %d conversations, pool %s" % (N, gauge()))
