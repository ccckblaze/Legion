"""The admission floor, on an agent's own turn pattern: turn 2 costs what, and does a pause pay it back?

Production read `queue_ms` p50 7.2 s on 419 warm deep requests with the lane otherwise idle
(docs/ac922-decode-window-anatomy.md S66), and the log could not say who held the row. This fixture
makes the smallest shape that reproduces the pattern and reads the new `admission waited` line:

  T1  a deep prompt, cold, short reply
  T2  the same conversation + the reply + a little new text, sent back-to-back  (the writer for
      T1's tail is still linking when this one arrives - the hydrate gate's own precondition)
  T3  as T2 with a 30 s pause first (the writer is certainly done)
  T4  as T2 again, back-to-back (is the floor per turn or only the first?)

Reports what the engine reports: queue_ms, prompt/cached tokens, wall, tg. No model text printed.
env: LB_URL, LB_API_KEY, LB_MODEL, RT_TURNS (prompt chars, default 60000), RT_PAUSE (default 30)
"""
import json
import os
import secrets
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8099").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
PLEN = int(os.environ.get("RT_TURNS", "60000"))
PAUSE = float(os.environ.get("RT_PAUSE", "30"))

PAD = "alpha bravo charlie delta echo foxtrot golf hotel india juliet "
# RT_TURNS is characters and this repeats a 64-char line, so the token count lands near
# chars / 3.262 (the tokenizer's measured rate on this pad): 600_000 chars ~ 184 K tokens,
# which is the depth production's admission floor was read at.
head = "u" + secrets.token_hex(6) + " " + PAD * max(1, int(PLEN / len(PAD)))


def ask(msgs, gen=60):
    body = {"model": MODEL, "messages": msgs, "max_tokens": gen, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY,
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=3600))
    except urllib.error.HTTPError as exc:
        # a 400 here is almost always the shape (prompt + max_tokens over the context) and the
        # engine says which, in the body; without it a wasted arm reads as an engine fault
        raise SystemExit("HTTP %d: %s" % (exc.code, exc.read().decode("utf-8", "ignore")[:400]))
    wall = time.time() - t0
    t = d.get("timings", {})
    u = d.get("usage", {})
    return {
        "ptok": u.get("prompt_tokens", 0),
        "ctok": (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
        # Legion's own field, in milliseconds (src/api/openai/mod.rs `Timings::queue_ms`).
        "queue_ms": t.get("queue_ms") or 0.0,
        "tg": t.get("predicted_per_second", 0.0),
        "pp": t.get("prompt_per_second", 0.0),
        "wall": wall,
        "text": d["choices"][0]["message"]["content"] or "",
    }


def line(tag, r):
    print("%s ptok=%d ctok=%d queue_ms=%.0f pp=%.1f tg=%.1f wall=%.2f" % (
        tag, r["ptok"], r["ctok"], r["queue_ms"], r["pp"], r["tg"], r["wall"]), flush=True)


base = [{"role": "user", "content": head + " Reply with one short sentence."}]
r1 = ask(base)
line("T1", r1)
# The conversation as an agent would continue it: the reply, then new work.
grow = [{"role": "user", "content": head + " Reply with one short sentence."},
        {"role": "assistant", "content": r1["text"][:200]},
        {"role": "user", "content": "Same file, new diff hunk: " + PAD * 40 + " Reply briefly."}]
r2 = ask(grow)
line("T2", r2)
time.sleep(PAUSE)
r3 = ask(grow)
line("T3(pause=%ds)" % PAUSE, r3)
r4 = ask(grow)
line("T4", r4)
