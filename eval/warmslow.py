"""Why does a warm turn's prefill_seconds run to 15-38 s for 169-3537 new tokens?

The production boot (docs/ac922-agent-storm-floor.md) shows the engine's decode steps at 36 ms
while a warm turn's `prefill_seconds` spans hundreds of them. Two stories fit: the row never
enters the step's chunk list (so its `prefill_seconds` is mostly waiting for a turn at the
budget), or it enters with a chunk so small that it pays a prompt-bearing step's whole expert
sweep for a few hundred tokens. They need different tickets, and only the step log can tell
them apart: run the lane with `LEGION_DEBUG_STEP_TIMING=2` (every prompt-bearing step, not the
64th) and this fixture marks the wall-clock window of every turn so the steps can be attributed.

Sequence:

  A  one deep conversation, cold                                (sets the shared prefix)
  T1..Tn  follow-up turns, each adding WS_DTOK chars, replying  (the warm tails)

With WS_COMPETE=1 a second, unrelated cold deep prompt runs alongside the whole sequence: that is
the production shape (a deep row reading while agent turns come back), and it is what puts the
warm tails behind a lead that takes the whole budget.

Writes one JSON line per turn: wall/queue/prefill/prompt/new tokens and the window
(t0,t1 as UTC ISO) the caller intersects with `step timing` lines.
env: LB_URL, LB_API_KEY, LB_MODEL, WS_PROMPT (chars, default 150000), WS_TURNS (default 6),
     WS_DTOK (chars per turn, default 1000), WS_GEN (default 64), WS_COMPETE (default 0)
"""
import json
import os
import secrets
import threading
import time
import urllib.request
import urllib.error

URL = os.environ.get("LB_URL", "http://127.0.0.1:8091").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
PLEN = int(os.environ.get("WS_PROMPT", "150000"))
TURNS = int(os.environ.get("WS_TURNS", "6"))
DTOK = int(os.environ.get("WS_DTOK", "1000"))
GEN = int(os.environ.get("WS_GEN", "64"))
COMPETE = int(os.environ.get("WS_COMPETE", "0"))
PAD = "alpha bravo charlie delta echo foxtrot golf hotel india juliet "


def iso(t):
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t))


def fill(n, mark):
    return "u%s %s" % (mark, PAD * max(1, int(n / len(PAD))))


def ask(msgs, gen=None):
    body = {"model": MODEL, "messages": msgs, "max_tokens": gen or GEN, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "x-api-key": KEY,
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        d = json.load(urllib.request.urlopen(req, timeout=7200))
    except urllib.error.HTTPError as exc:
        raise SystemExit("HTTP %d: %s" % (exc.code, exc.read().decode("utf-8", "ignore")[:400]))
    t1 = time.time()
    t = d.get("timings", {})
    return {
        "wall": round(t1 - t0, 3), "t0": iso(t0), "t1": iso(t1),
        "queue_ms": t.get("queue_ms"), "prefill_seconds": t.get("prefill_seconds") or t.get("prompt_ms"),
        "ptok": t.get("prompt_n") or t.get("prompt_tokens") or 0,
        "ctok_cached": t.get("cached_n") or t.get("prompt_cache_hit_tokens") or 0,
        "gen": len(d.get("choices", [{}])[0].get("message", {}).get("content") or "") // 4,
        "tg": t.get("predicted_per_second") or t.get("decode_tok_s"),
    }


def main():
    mark = secrets.token_hex(4)
    msgs = [{"role": "user", "content": fill(PLEN, mark) + " Reply with OK."}]

    rival = []
    if COMPETE:
        rival = [{"role": "user", "content": fill(PLEN, secrets.token_hex(4)) + " Reply with OK."}]
        threading.Thread(target=lambda: ask(rival, 8), daemon=True).start()
        time.sleep(0.2)

    r = ask(msgs, 8)
    print(json.dumps({"turn": "A-cold", **r}), flush=True)
    msgs.append({"role": "assistant", "content": "OK"})
    for i in range(TURNS):
        msgs.append({"role": "user", "content": fill(DTOK * 3.2, "t%d%s" % (i, mark)) + " Reply with OK."})
        r = ask(msgs)
        print(json.dumps({"turn": "T%d" % (i + 1), **r}), flush=True)
        msgs.append({"role": "assistant", "content": "OK"})


main()
