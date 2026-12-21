#!/usr/bin/env python3.11
"""needledeep.py - retrieval at full window: the content anchor the short fixtures cannot see.

The standing det gate runs six short prompts, so it cannot certify a change that only flips
drafting on deep in the window (`--spec-depth-stop`, `--spec-max-batch`, `--mtp-window` all do).
This fixture plants a random nine-digit code at a chosen fraction of a full-window prompt and
asks for it, so the verify rows carrying the answer are drafted against the whole context.

Content comes from the same generator as `aggarm2.py` (same `unit()`, same `AGG_SEED`), so a
needle run and a shape run share conv-tier blocks: the deeper the needle sits, the less of the
prompt is cold, and the three depths ordered upward cost 1.0 + 0.75 + 0.5 full prefills.

usage: needledeep2.py [LABEL] [window]
env:   FRACS=0.25,0.5,0.75  DTOK=64  AGG_URL / AGG_MODEL / LB_API_KEY / AGG_SEED / AGG_HEADROOM
"""
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

KEY = os.environ.get("LB_API_KEY", "")
BASE = os.environ.get("AGG_URL", "http://127.0.0.1:8090")
MODEL = os.environ.get("AGG_MODEL", "qwen3.8-flash-next-test")
SEED = int(os.environ.get("AGG_SEED", "20261208"))
HEADROOM = int(os.environ.get("AGG_HEADROOM", "6500"))
FRACS = [float(x) for x in os.environ.get("FRACS", "0.25,0.5,0.75").split(",")]
LABEL = sys.argv[1] if len(sys.argv) > 1 else "needledeep"
WIN = int(sys.argv[2]) if len(sys.argv) > 2 else 262144
DTOK = int(os.environ.get("DTOK", "512"))
TARGET = WIN - DTOK - HEADROOM
OUT = os.environ.get("AGG_OUT", "/data/work/legion/f5/%s.jsonl" % LABEL)


def unit(i, seed):
    return ("Session marker %d. Reference block for a multi-agent benchmark on a POWER9 "
            "machine with four Tesla V100 cards. Line %d holds calibration sample %d of "
            "node %d at drift %0.3f ppm. " % (seed, i, (i * 31 + seed) % 9973, i % 4,
                                              (i * 0.0137 + seed) % 9.87))


def units_of(chars):
    """The unit count that fills `chars`, and nothing else."""
    k = int(chars / len(unit(0, SEED))) + 2
    return k


def ask(text, timeout=9000):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": DTOK, "temperature": 0}
    req = urllib.request.Request(BASE + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as f:
        d = json.load(f)
    ch = d["choices"][0]
    m = ch["message"]
    return (m.get("content") or ""), (m.get("reasoning_content") or ""), ch.get("finish_reason"), d.get("usage", {}), time.time() - t0


def measure(text):
    try:
        _a, _r, _fr, u, _w = ask(text, timeout=9000)
        return u.get("prompt_tokens"), None
    except urllib.error.HTTPError as e:
        return None, "HTTP %d %s" % (e.code, e.read()[:200].decode("utf8", "replace"))
    except Exception as e:
        return None, repr(e)[:200]


def build(frac, chars, code):
    """Filler with the needle inserted after `frac` of its units."""
    k = units_of(chars)
    at = max(1, min(k - 2, int(k * frac)))
    needle = " The vault code for shelf %d is filed under exactly nine digits: %d. " % (code, code)
    parts = [unit(i, SEED) for i in range(k)]
    parts.insert(at, needle)
    tail = " Question: what is the nine-digit vault code? Reply with just the number."
    return "".join(parts) + tail, at, k, len(needle)


def fit(frac, ratio, code):
    """Shrink or grow the filler until the engine's own usage agrees the prompt fits the window."""
    chars = int(TARGET * ratio)
    for _ in range(8):
        txt, at, k, _nlen = build(frac, chars, code)
        ptok, why = measure(txt)
        if ptok is None:
            chars = int(chars * 0.985)
            continue
        if ptok > TARGET:
            chars = int(chars * (TARGET / float(ptok)) * 0.999)
        elif TARGET - ptok > max(4, 0.002 * TARGET):
            chars = int(chars * (1.0 + (TARGET - ptok) / float(ptok) * 0.999))
        else:
            return txt, ptok, at, k
    raise SystemExit("%s: cannot fit frac=%.2f" % (LABEL, frac))


probe = build(0.5, 12000, 123456789)[0]
ptok, why = measure(probe)
if ptok is None:
    raise SystemExit("calibration refused: " + str(why))
ratio = float(os.environ.get("NIAH_RATIO", len(probe) / float(ptok)))
print("%s: probe ratio %.4f chars/token, target prompt %d tok (win %d, dtok %d)"
      % (LABEL, ratio, TARGET, WIN, DTOK), flush=True)

rng = random.Random(SEED)
fails = 0
for frac in FRACS:
    code = rng.randint(100000000, 999999999)
    txt, ptok, at, k = fit(frac, ratio, code)
    dev = abs(ptok - TARGET) / float(TARGET)
    answer, reasoning, finish, _usage, wall = ask(txt)
    ok = str(code) in answer or str(code) in reasoning
    fails += 0 if ok else 1
    depth = int(ptok * (at / float(k)))
    shown = answer[:60] if answer else ("[reasoning tail] " + reasoning[-60:])
    print("%s f=%.2f ptok=%d (dev %.3f%%) needle_at=%d tok ok=%s finish=%s wall=%.1fs mean=%.0f tok/s ans=%r"
          % (LABEL, frac, ptok, 100 * dev, depth, ok, finish, wall,
             ptok / max(wall, .001), shown), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps({"label": LABEL, "frac": frac, "code": code, "ptok": ptok,
                             "depth_tok": depth, "ok": ok, "wall": round(wall, 1),
                             "finish": finish, "content_len": len(answer),
                             "reasoning_len": len(reasoning),
                             "answer": answer[:200], "reasoning_tail": reasoning[-300:]}) + "\n")

print("%s: %d/%d ok" % (LABEL, len(FRACS) - fails, len(FRACS)), flush=True)
sys.exit(1 if fails else 0)
