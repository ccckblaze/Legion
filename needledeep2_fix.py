#!/usr/bin/env python3.11
"""needledeep2_fix.py - NIAH at full window, corrected for two lane defects found 2026-12-20:

1. The chars->tokens ratio calibrated on a 4K probe undercounts a 260K prompt by ~2.2%
   (chat-template and repeated-unit token merge), so the fit loop shipped prompts that were
   instantly 400'd (`context_length_exceeded`).  Fix: the 400 body carries the engine's exact
   prompt-token count; parse it and converge on that instead of the probe ratio.
2. `measure()` used to burn a full cold prefill and then re-ask the same text for grading.
   Fix: the accepting measure pass IS the graded pass (same fixed text, same depth the live
   lane serves) -- half the wall time, same semantics.

usage: needledeep2_fix.py [LABEL] [window]   (same env as needledeep2.py)
"""
import json, os, random, re, sys, time, urllib.error, urllib.request

KEY = os.environ.get("LB_API_KEY", "")
BASE = os.environ.get("AGG_URL", "http://127.0.0.1:8090")
MODEL = os.environ.get("AGG_MODEL", "qwen3.8-flash-next-test")
SEED = int(os.environ.get("AGG_SEED", "20261208"))
HEADROOM = int(os.environ.get("AGG_HEADROOM", "24"))
FRACS = [float(x) for x in os.environ.get("FRACS", "0.25,0.5,0.75").split(",")]
LABEL = sys.argv[1] if len(sys.argv) > 1 else "needledeep"
WIN = int(sys.argv[2]) if len(sys.argv) > 2 else 262144
DTOK = int(os.environ.get("DTOK", "64"))
TARGET = WIN - DTOK - HEADROOM
OUT = os.environ.get("AGG_OUT", "/data/work/legion/f5/%s.jsonl" % LABEL)
CLX = re.compile(r"prompt is (\d+) tokens")

def unit(i, seed):
    return ("Session marker %d. Reference block for a multi-agent benchmark on a POWER9 "
            "machine with four Tesla V100 cards. Line %d holds calibration sample %d of "
            "node %d at drift %0.3f ppm. " % (seed, i, (i * 31 + seed) % 9973, i % 4,
                                              (i * 0.0137 + seed) % 9.87))

def units_of(chars):
    return int(chars / len(unit(0, SEED))) + 2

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

def measure_or_grade(text):
    """One pass: 400 -> exact engine count (free, instant); 200 -> full graded row."""
    try:
        a, r, fr, u, w = ask(text, timeout=9000)
        return ("graded", {"ptok": u.get("prompt_tokens"), "answer": a,
                           "reasoning": r, "finish": fr, "wall": w})
    except urllib.error.HTTPError as e:
        if e.code == 400:
            b = e.read()[:400].decode("utf8", "replace")
            m = CLX.search(b)
            if m:
                return ("over", int(m.group(1)))
        return ("error", "HTTP %d %s" % (e.code, b[:120]))
    except Exception as e:
        return ("error", repr(e)[:120])

def build(frac, chars, code):
    k = units_of(chars)
    at = max(1, min(k - 2, int(k * frac)))
    needle = " The vault code for shelf %d is filed under exactly nine digits: %d. " % (code, code)
    parts = [unit(i, SEED) for i in range(k)]
    parts.insert(at, needle)
    tail = " Question: what is the nine-digit vault code? Reply with just the number."
    return "".join(parts) + tail, at, k

def fit(frac, ratio, code):
    chars = int(TARGET * ratio)
    for attempt in range(6):
        txt, at, k = build(frac, chars, code)
        kind, val = measure_or_grade(txt)
        if kind == "graded":
            return txt, at, k, val
        if kind == "over":
            print("fit f=%.2f n%d engine says %d tok (target %d), shrink" % (frac, attempt, val, TARGET), flush=True)
            chars = int(chars * (TARGET / float(val)) * 0.999)
        else:
            print("fit f=%.2f n%d %s, shrink" % (frac, attempt, val, ), flush=True)
            chars = int(chars * 0.985)
    raise SystemExit("%s: cannot fit frac=%.2f" % (LABEL, frac))

rng = random.Random(SEED)
fails = 0
for frac in FRACS:
    code = rng.randint(100000000, 999999999)
    txt, at, k, g = fit(frac, 3.0996, code)
    ptok = g["ptok"]
    dev = abs(ptok - TARGET) / float(ptok)
    ok = str(code) in g["answer"] or str(code) in g["reasoning"]
    fails += 0 if ok else 1
    depth = int(ptok * (at / float(k)))
    shown = g["answer"][:60] if g["answer"] else ("[reasoning tail] " + g["reasoning"][-60:])
    print("%s f=%.2f ptok=%d (dev %.3f%%) needle_at=%d tok ok=%s finish=%s wall=%.1fs mean=%.0f tok/s ans=%r"
          % (LABEL, frac, ptok, 100 * dev, depth, ok, g["finish"], g["wall"],
             ptok / max(g["wall"], .001), shown), flush=True)
    with open(OUT, "a") as fh:
        fh.write(json.dumps({"label": LABEL, "frac": frac, "code": code, "ptok": ptok,
                             "depth_tok": depth, "ok": ok, "wall": round(g["wall"], 1),
                             "finish": g["finish"], "content_len": len(g["answer"]),
                             "reasoning_len": len(g["reasoning"]),
                             "answer": g["answer"][:200], "reasoning_tail": g["reasoning"][-300:]}) + "\n")

print("%s: %d/%d ok" % (LABEL, len(FRACS) - fails, len(FRACS)), flush=True)
sys.exit(1 if fails else 0)
