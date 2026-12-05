"""Does a warm turn pay a concurrent cold prefill's step? The floor S66 could not attribute.

r5t's first shape parked the pool to 99.7 % and still admitted every turn in 1-9 ms, so "the pool is
full" is not production's floor. The other candidate the boot log fits is time, not capacity: the
engine decides admission at a step boundary, and during a cold deep storm a step is seconds long, so
a turn that arrives mid-step waits out someone else's prefill. `queue_ms` p50 7.2 s is about the
length of a 130 K-token prefill step, which is why this fixture measures exactly that.

Sequence, after the caller has parked the pool:

  A  the deep conversation, cold, short reply                    (the thing the turns will reuse)
  B  a follow-up turn with the lane otherwise quiet               (the control: pays nothing)
  C  two *other* cold deep prompts started, and the same follow-up sent <=1 s later
  D  the follow-up again, once the storm drains                   (did it persist, or was it only the storm?)

Reports queue_ms / wall for B, C and D. env: LB_URL, LB_API_KEY, LB_MODEL, RT_TURNS (chars),
RT_STORM (concurrent cold prompts, default 2), RT_STORM_TOKENS (chars, default RT_TURNS)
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
STORM = int(os.environ.get("RT_STORM", "2"))
SLEN = int(os.environ.get("RT_STORM_TOKENS", str(PLEN)))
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
        d = json.load(urllib.request.urlopen(req, timeout=3600))
    except urllib.error.HTTPError as exc:
        raise SystemExit("HTTP %d: %s" % (exc.code, exc.read().decode("utf-8", "ignore")[:400]))
    t = d.get("timings", {})
    return {"wall": time.time() - t0,
            "queue_ms": t.get("queue_ms"),
            "ptok": t.get("prompt_n") or t.get("prompt_tokens") or 0,
            "ctok": t.get("cached_n") or t.get("prompt_cache_hit_tokens") or 0}


def show(tag, r):
    print("  %-6s queue_ms %-8s wall %6.2f s  prompt %6d cached %6d"
          % (tag, r["queue_ms"], r["wall"], r["ptok"], r["ctok"]), flush=True)


# The follow-up must not repeat the deep prompt: the conversation already carries it, so doing so
# doubles the prompt (2 x 178 K = 356 K) and the server answers 400 "prompt is 266761 tokens, the
# context is 262144" before the request is ever admitted. That is what made r5t's and F4's first
# attempts print warm n=0 - the turns they billed never entered the queue. A production warm turn
# is the opposite shape: the whole deep prefix cached, a few dozen new tokens (an agent's next step).
deep = fill(PLEN)
conv = [{"role": "user", "content": deep}]
show("A cold", r := ask(conv))
follow = "And in one line: what changed? " + secrets.token_hex(3)


def turn(tag):
    show(tag, ask(conv + [{"role": "user", "content": "note " + secrets.token_hex(3)},
                          {"role": "assistant", "content": "noted"},
                          {"role": "user", "content": follow}]))


turn("B quiet")

storm = []
for _ in range(STORM):
    th = threading.Thread(target=lambda p=fill(SLEN): ask([{"role": "user", "content": p}]), daemon=True)
    storm.append(th)
t_start = time.time()
for th in storm:
    th.start()
time.sleep(0.5)
turn("C storm")
for th in storm:
    th.join()
print("  storm drained in %.1f s (%d cold prompts)" % (time.time() - t_start, STORM), flush=True)

turn("D after")
