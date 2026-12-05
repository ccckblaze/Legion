"""A turn arriving while several deep windows are already decoding - production's actual concurrency.

r5t parked the pool to 99.7 % and admission still cost 1-9 ms, so parked K/V is not the floor:
finished conversations hold no window. Production's shape is different in kind - several deep turns
decoding at once, each holding `prompt + max_tokens` of the `--resident-window-budget`, which at
1 310 720 tokens and 32 768 of default generation is about six full-window rows. This sends a turn
into that shape and separates the two remaining explanations:

  A  the deep conversation, cold                                   (so its follow-ups can hit cache)
  W  `RT_WAVE` background deep requests, long answers, left decoding
  B  the cached follow-up while they decode                       (a deep turn: cost 133 K + 32 K)
  C  a 2 K-token request while they decode                    (a cheap turn: cost 2 K + 32 K)
  D  the follow-up again after they drain

If B and C are both held roughly a step's length, the floor is the step boundary - admission is
decided between steps and a step is seconds. If B is held much longer than a step while C gets in
sooner or later, the resident-window budget is the wall, and the fix is sizing, not scheduling.

env: LB_URL, LB_API_KEY, LB_MODEL, RT_TURNS (chars), RT_WAVE (default 3), RT_WAVE_GEN (default 4096)
"""
import json
import os
import secrets
import threading
import time
import urllib.request
import urllib.error

URL = os.environ.get("LB_URL", "http://127.0.0.1:8099").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
PLEN = int(os.environ.get("RT_TURNS", "600000"))
WAVE = int(os.environ.get("RT_WAVE", "3"))
WGEN = int(os.environ.get("RT_WAVE_GEN", "4096"))
PAD = "alpha bravo charlie delta echo foxtrot golf hotel india juliet "


def fill(n):
    return "u" + secrets.token_hex(6) + " " + PAD * max(1, int(n / len(PAD)))


def ask(msgs, gen=40):
    body = {"model": MODEL, "messages": msgs, "max_tokens": gen, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY,
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=5400))
    except urllib.error.HTTPError as exc:
        raise SystemExit("HTTP %d: %s" % (exc.code, exc.read().decode("utf-8", "ignore")[:400]))
    t = d.get("timings", {})
    return {"wall": time.time() - t0, "queue_ms": t.get("queue_ms"),
            "ptok": t.get("prompt_n") or t.get("prompt_tokens") or 0,
            "ctok": t.get("cached_n") or t.get("prompt_cache_hit_tokens") or 0}


def state(tag):
    try:
        req = urllib.request.Request(URL + "/metrics", headers={"x-api-key": KEY})
        g = {}
        for ln in urllib.request.urlopen(req, timeout=10).read().decode().splitlines():
            k = ln.split()[0]
            if k in ("legion_engine_running", "legion_engine_waiting", "legion_engine_kv_blocks_used"):
                g[k.split("_")[-1]] = int(float(ln.split()[-1]))
        print("  %-14s running %-2s waiting %-3s kv_used %s" % (tag, g.get("running"), g.get("waiting"),
                                                                g.get("used")), flush=True)
    except Exception as e:
        print("  %-14s state-fail %s" % (tag, type(e).__name__), flush=True)


def show(tag, r):
    print("  %-14s queue_ms %-8s wall %7.2f s  prompt %6d cached %6d"
          % (tag, r["queue_ms"], r["wall"], r["ptok"], r["ctok"]), flush=True)


deep = fill(PLEN)
conv = [{"role": "user", "content": deep}]
show("A cold", ask(conv))

stop = threading.Event()


def rider():
    while not stop.is_set():
        ask([{"role": "user", "content": fill(PLEN)}], gen=WGEN)


threads = [threading.Thread(target=rider, daemon=True) for _ in range(WAVE)]
for th in threads:
    th.start()
for _ in range(60):
    time.sleep(3)
    req = urllib.request.Request(URL + "/metrics", headers={"x-api-key": KEY})
    try:
        txt = urllib.request.urlopen(req, timeout=10).read().decode()
    except Exception:
        continue
    if int(float([l for l in txt.splitlines() if l.startswith("legion_engine_running")][0].split()[-1])) >= WAVE:
        break
# As in stormturn: the conversation already carries `deep`, so repeating it here doubles the prompt
# past the 262 144-token context and the request is refused before admission (warm n=0).
state("wave up")
follow = "And in one line: what changed? " + secrets.token_hex(3)
msgs = conv + [{"role": "user", "content": "note " + secrets.token_hex(3)},
               {"role": "assistant", "content": "noted"},
               {"role": "user", "content": follow}]
show("B deep turn", ask(msgs))
show("C short turn", ask([{"role": "user", "content": "How many whole hours are in 300 minutes? "
                                                      "Reply with just the number."}]))
time.sleep(30)
show("D deep again", ask(msgs))
stop.set()
for th in threads:
    th.join(timeout=90)
state("wave down")
