#!/usr/bin/env python3.11
# looppm.py - the first-token distribution behind the loop deep-window EOS cliff (docs 59.15).
#
# The replay proved the cliff is decision-level (ignore_eos answers, plain emits nothing), but a
# decision needs its numbers: how large is the EOS margin at prompt-end, and does the same text
# under the same binary without the loop tier show the same ordering.
#
# Why the request looks like this:
#   plain, 8 tokens        - reproduce the cliff on this lane (ctok=0 expected, nothing visible).
#   ignore_eos + logprobs  - the engine captures the raw logits row before sampling when logprobs
#                            is asked (lm.rs:12315 keep_raw), and a row is only emitted with a
#                            VISIBLE token (stream.rs:126) - EOS itself is invisible, so the row
#                            carrying the margin is the first forced non-EOS token's row. Its
#                            top_logprobs list contains EOS with its true logprob: the margin, in
#                            one number.
# Prints token pieces and floats only (numbers and short words; no conversation text).
#
# env: PM_URL, LB_API_KEY, AGG_MODEL, PM_TEXT (default f6/rp-fit-0.25.txt), PM_TAG
import json, os, time, urllib.request

URL = os.environ.get("PM_URL", "http://127.0.0.1:8099")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("AGG_MODEL", "qwen3.8-flash-next-test")
TEXT = open(os.environ.get("PM_TEXT", "/data/work/legion/f6/rp-fit-0.25.txt")).read()
TAG = os.environ.get("PM_TAG", "x")


def post(body):
    body = dict({"model": MODEL, "messages": [{"role": "user", "content": TEXT}]}, **body)
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as f:
        d = json.load(f)
    return d, time.time() - t0


d, wall = post({"max_tokens": 8, "temperature": 0})
c = d["choices"][0]
print("%s plain: ctok=%s finish=%s wall=%.1fs" % (TAG, d["usage"]["completion_tokens"],
      c.get("finish_reason"), wall), flush=True)

d, wall = post({"max_tokens": 1, "temperature": 0, "ignore_eos": True,
                "logprobs": True, "top_logprobs": 10})
ch = d["choices"][0]
lp = (ch.get("logprobs") or {}).get("content") or []
print("%s eos_forced: ctok=%s rows=%d wall=%.1fs" % (TAG, d["usage"]["completion_tokens"],
      len(lp), wall), flush=True)
if lp:
    row = lp[0]
    print("%s first=%r lp=%.4f" % (TAG, row["token"], row["logprob"]), flush=True)
    for tok, p in sorted([(t["token"], t["logprob"]) for t in row.get("top", [])], key=lambda x: -x[1]):
        print("   %8.4f  %r" % (p, tok), flush=True)
else:
    print("%s NO-LOGPROB-ROWS (engine rejected logprobs?)" % TAG, flush=True)
print("LOOPM-DONE", flush=True)
