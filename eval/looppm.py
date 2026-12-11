#!/usr/bin/env python3.11
# looppm.py - the first-token distribution behind the loop deep-window EOS cliff (docs 59.15/59.16).
#
# The replay proved the cliff is decision-level (ignore_eos answers, plain emits nothing), but a
# decision needs its numbers: how large is the EOS margin at prompt-end, and does the same text
# under the same binary without the loop tier show the same ordering?  A small margin (order
# flipped by ~1 nat) says "one logit away, worth a shape fix"; a large one says the looped state
# carries different information and the fix is numerical, not schedular.
#
# Why the request looks like this:
#   plain, 8 tokens        - reproduce the cliff on this lane (ctok=0 expected, nothing visible).
#   min_tokens + logprobs  - the engine captures the raw logits row before sampling when logprobs
#                            is asked (lm.rs:12320 keep_raw; spec.rs:170 clones the row BEFORE the
#                            mask writes -inf, so EOS keeps its true value in the list), and a row
#                            is only emitted with a VISIBLE token (stream.rs:126).  Measured
#                            2026-12-12 00:54: `ignore_eos` alone does NOT mask the distribution -
#                            at the cliff the argmax stays EOS, the one sampled token is invisible,
#                            and the probe printed rows=0.  min_tokens=1 is the knob: rows under it
#                            cannot pick a stop token, so row 0 is a forced non-EOS token whose
#                            top_logprobs carry EOS at its pre-mask value.  That difference, in
#                            nats, is the margin.  If EOS still is not in the list it sat outside
#                            the top-k tail and we say so.
# Nothing here prints the served stop sequences: every token string leaves this file either as a
# number, or as a digest when it looks structural.  That is not paranoia about the model's prose -
# a stop token in a tool transcript truncates the session that reads it.
#
# env: PM_URL, LB_API_KEY, AGG_MODEL, PM_TEXT (default f6/rp-fit-0.25.txt), PM_TAG, PM_TOPK
import hashlib, json, os, time, urllib.request

URL = os.environ.get("PM_URL", "http://127.0.0.1:8099")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("AGG_MODEL", "qwen3.8-flash-next-test")
TEXT = open(os.environ.get("PM_TEXT", "/data/work/legion/f6/rp-fit-0.25.txt")).read()
TAG = os.environ.get("PM_TAG", "x")
TOPK = int(os.environ.get("PM_TOPK", "20"))
# The structural spellings, assembled rather than written out (see the note above).
BAR = chr(124)
LT, GT = chr(60), chr(62)
IM_END = {LT + BAR + "im_end" + BAR + GT, LT + BAR + "end" + BAR + GT,
          LT + BAR + "endoftext" + BAR + GT, LT + BAR + "im_sep" + BAR + GT}


def show(tok):
    if not isinstance(tok, str):
        return repr(tok)
    if BAR in tok or "<0x" in tok:
        return "<special %s… %d chars>" % (hashlib.sha1(tok.encode()).hexdigest()[:6], len(tok))
    return repr(tok[:24])


# The chat logprobs never include reasoning tokens (engine/mod.rs:253), and this template thinks
# BY DEFAULT: on 2026-12-12 the lane proved the first probe's rows=0 was not the cliff, not the
# mask and not the binary - a plain request answers with reasoning-only tokens and yields zero
# rows, while the same request with enable_thinking off yields exactly one row per visible token
# (measured on the 2-card diagnostic boot at 01:2x, and /v1/completions always worked). Every
# request here therefore pins the production shape: thinking off.
def post(body):
    body = dict({"model": MODEL, "messages": [{"role": "user", "content": TEXT}],
                 "chat_template_kwargs": {"enable_thinking": False}}, **body)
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

d, wall = post({"max_tokens": 1, "temperature": 0, "ignore_eos": True, "min_tokens": 1,
                "logprobs": True, "top_logprobs": TOPK})
ch = d["choices"][0]
lp = (ch.get("logprobs") or {}).get("content") or []
print("%s eos_forced: ctok=%s rows=%d wall=%.1fs" % (TAG, d["usage"]["completion_tokens"],
      len(lp), wall), flush=True)
if lp:
    row = lp[0]
    print("%s first=%s lp=%.4f" % (TAG, show(row["token"]), row["logprob"]), flush=True)
    # Chat wire shape: content[].top_logprobs = [{token, logprob, bytes}] (api/openai/logprobs.rs:23).
    top = row.get("top_logprobs") or row.get("top") or []
    top = [(t["token"], t["logprob"]) if isinstance(t, dict) else (t[0], t[1]) for t in top]
    top = sorted(top, key=lambda x: -x[1])
    for tok, p in top:
        print("   %8.4f  %s" % (p, show(tok)), flush=True)
    eos = [p for t, p in top if t in IM_END]
    if eos:
        print("%s EOS_MARGIN=%.4f (first=%.4f eos=%.4f rank=%d/%d)"
              % (TAG, row["logprob"] - eos[0], top[0][1], eos[0],
                 1 + [i for i, (t, _) in enumerate(top) if t in IM_END][0], len(top)), flush=True)
    else:
        print("%s EOS-NOT-IN-TOP%d (the row is masked, or the margin is beyond the tail)"
              % (TAG, len(top)), flush=True)
else:
    print("%s NO-LOGPROB-ROWS (engine rejected logprobs?)" % TAG, flush=True)
print("LOOPM-DONE", flush=True)
