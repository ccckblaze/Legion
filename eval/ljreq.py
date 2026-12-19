#!/usr/bin/env python3.11
"""loop-migrate P0 arm requests: greedy, fixed prompts, byte-stable text out.

Writes <out>/<tag>.txt (the concatenated completions, one per line) and <out>/<tag>.json
(usage + client-side rate). Greedy so the only thing under test is the graph's arithmetic.
"""
import json
import sys
import time
import urllib.request

port, tag, outdir, key = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
filler = (
    "The AC922 node streams MoE experts from host memory over NVLink2 while the KV cache pages "
    "sit in the same pool, so a decode step waits on neither the link nor the matrix units.\n"
)


def prompt_tokens(approx_tokens):
    # ~3.26 chars per token on this tokenizer (measured in the cold-storm fixture).
    n = max(1, int(approx_tokens * 3.26 / len(filler)))
    return filler * n


CASES = [
    ("short", "Reply with exactly one sentence: why is a least-recently-used cache a poor "
              "approximation for a set of items whose access counts differ by a large factor?", 96),
    ("mid", prompt_tokens(2000) + "\nQuestion in one sentence: what does the paragraph above repeat?\n", 48),
    ("long", prompt_tokens(6000) + "\nIn one sentence, name the two resources the text says a step "
                                   "does not wait on.\n", 48),
]

rows, lines = [], []
for name, text, maxtok in CASES:
    body = {
        "model": "qwen3.8-flash-next",
        "messages": [{"role": "user", "content": text}],
        "temperature": 0,
        "stream": False,
        "max_tokens": maxtok,
    }
    req = urllib.request.Request(
        "http://127.0.0.1:%s/v1/chat/completions" % port,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        j = json.loads(r.read().decode())
    el = time.time() - t0
    u = j.get("usage", {})
    ct = j["choices"][0]["message"]["content"] or ""
    tok = u.get("completion_tokens", 0)
    rows.append({"name": name, "prompt_tokens": u.get("prompt_tokens"), "completion_tokens": tok,
                 "wall_s": round(el, 3), "tg": round(tok / el, 3) if el > 0 else None,
                 "sha": __import__("hashlib").sha256(ct.encode()).hexdigest()[:16]})
    lines.append(ct)
    print("case %-6s pt=%-6s ct=%-4s wall=%7.3fs tg=%6.2f" %
          (name, u.get("prompt_tokens"), tok, el, (tok / el) if el else 0), flush=True)

with open("%s/%s.txt" % (outdir, tag), "w") as f:
    f.write("\n".join(lines) + "\n")
with open("%s/%s.json" % (outdir, tag), "w") as f:
    json.dump(rows, f, indent=1)
import hashlib
print("ARMTEXT-SHA", hashlib.sha256(open("%s/%s.txt" % (outdir, tag), "rb").read()).hexdigest()[:32])
