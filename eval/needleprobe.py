#!/usr/bin/env python3.11
# needleprobe.py - is an empty deep-window answer a property of the shape, or one unlucky prompt?
#
# S85Q's frac=0.25 needle at prompt 261 377 came back completion_tokens=0, finish=stop, with nothing
# in content or reasoning (f6/q-needle-cold.jsonl). The 12-09 anchor (ac922-mtp-longctx.md 1.3)
# answered the same fixture 3/3 non-empty. Two explanations are still alive:
#   (a) the loop tier's deep-window numerics now favour an immediate end-of-turn, or
#   (b) that one prompt ends on something the model reads as "already answered".
# This probe asks fresh random needles at three window depths, twice each where the first came back
# empty - the second with ignore_eos, so a first-token EOS cannot hide the rest of the answer.
# Prints and stores digests/integers only (content is truncated to 80 chars, which is a number).
#
# env: AGG_URL, LB_API_KEY, AGG_MODEL, PROBE_DEPTHS=262144,131072,8192, PROBE_REPEAT=2,
#      DTOK=512, PROBE_OUT, PROBE_RATIO=3.262, PROBE_FRAC=0.4, PROBE_SEED=20261211
import json, os, random, time, urllib.error, urllib.request

URL = os.environ.get("AGG_URL", "http://127.0.0.1:8099")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("AGG_MODEL", "qwen3.8-flash-next-test")
DEPTHS = [int(x) for x in os.environ.get("PROBE_DEPTHS", "262144,131072,8192").split(",")]
REPEAT = int(os.environ.get("PROBE_REPEAT", "2"))
DTOK = int(os.environ.get("DTOK", "512"))
OUT = os.environ.get("PROBE_OUT", "/data/work/legion/f6/needleprobe.jsonl")
RATIO = float(os.environ.get("PROBE_RATIO", "3.262"))
FRAC = float(os.environ.get("PROBE_FRAC", "0.4"))
SEED = int(os.environ.get("PROBE_SEED", "20261211"))

UNIT = ("A harbour master writes down the state of every rope, buoy and bell in the district, "
        "one numbered clause after another, so that a later reader can audit the season. ")


def ask(text, ignore_eos=False, timeout=5400):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": DTOK, "temperature": 0}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as f:
            d = json.loads(f.read().decode())
    except urllib.error.HTTPError as e:
        return {"ok": False, "err": "HTTP %d" % e.code, "detail": e.read()[:160].decode("utf8", "replace"),
                "wall": time.time() - t0}
    except Exception as e:
        return {"ok": False, "err": type(e).__name__, "detail": repr(e)[:160], "wall": time.time() - t0}
    ch = d["choices"][0]
    m = ch["message"]
    return {"ok": True, "content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
            "finish": ch.get("finish_reason"), "ptok": d["usage"]["prompt_tokens"],
            "ctok": d["usage"]["completion_tokens"], "cached": d["usage"].get("cached_tokens", 0),
            "wall": time.time() - t0}


def build(depth, code):
    """Numbered filler to `depth` tokens with one secret clause inserted at PROBE_FRAC."""
    target = depth * RATIO
    at = max(1, int(depth * 0.98 / (len(UNIT) / RATIO + 2) * FRAC))
    needle = " Clause %d carries the only secret: the vault code is %d. " % (at, code)
    parts, n, chars = [], 0, 0
    while chars < target:
        n += 1
        u = "%d. %s" % (n, UNIT)
        parts.append(u)
        chars += len(u)
        if n == at:
            parts.append(needle)
            chars += len(needle)
    return "".join(parts) + " Question: what is the vault code? Reply with just the number.", at, n


def one(depth, code, ignore_eos):
    text, at, clauses = build(depth, code)
    r = ask(text, ignore_eos=ignore_eos)
    r.update({"depth": depth, "code": code, "clause_at": at, "clauses": clauses,
              "ignore_eos": ignore_eos,
              "hit": str(code) in (r.get("content", "") + r.get("reasoning", ""))})
    return r


if __name__ == "__main__":
    rng = random.Random(SEED)
    for depth in DEPTHS:
        for _ in range(REPEAT):
            code = rng.randint(100000000, 999999999)
            a = one(depth, code, False)
            b = one(depth, code, True) if (a.get("err") or not a.get("ctok")) else None
            for r in [x for x in (a, b) if x]:
                with open(OUT, "a") as fh:
                    fh.write(json.dumps({k: (v[:80] if isinstance(v, str) else v) for k, v in r.items()}) + "\n")
                print("probe win=%d code=%d eos_free=%s ok=%s ptok=%s ctok=%s finish=%s hit=%s wall=%.1fs err=%s"
                      % (depth, code, r is b, r.get("ok"), r.get("ptok"), r.get("ctok"),
                         r.get("finish"), r.get("hit"), r.get("wall", 0), r.get("err", "")), flush=True)
    print("PROBE-DONE", flush=True)
