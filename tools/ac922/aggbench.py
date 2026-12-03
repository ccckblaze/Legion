#!/usr/bin/env python3
"""Measure aggregate decode on the engine's own numbers, not the client's token count.

usage: aggbench.py <label> <C> <win_tokens> <gen_tokens> [port] [log]

Why not read the stream: the served model spends the whole output budget on its chain of
thought, so a client that counts `output_text.delta` sees zero tokens on a fixture prompt
(measured 2026-12-03: 1024 reasoning deltas, 0 content deltas at max_output_tokens=1024).
The engine logs one `request done` line per request carrying `decode_tok_s`, measured from
completion tokens over the request's own decode span, so the aggregate is the sum of those
over the C concurrent requests of the pass. That is the number the multi-agent lane gets.

Prompts are per-stream distinct and filled with fresh text at the box's measured 3.262
chars/token, so the block-chain dedup cannot turn a cold pass into a fake warm one.
"""
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

LABEL = sys.argv[1]
C = int(sys.argv[2])
WIN = int(sys.argv[3])
GEN = int(sys.argv[4])
PORT = sys.argv[5] if len(sys.argv) > 5 else "8090"
LOG = sys.argv[6] if len(sys.argv) > 6 else None

KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
URL = "http://127.0.0.1:%s/v1/chat/completions" % PORT
CHARS = 3.262
DONE = re.compile(
    r"request done.*?prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
    r".*?seconds=([\d.]+) prefill_seconds=([\d.]+)(?: decode_tok_s=([\d.]+))?")

WORDS = ("reservoir sluice bearing gate strainer spillway penstock trunnion hinge actuator "
         "sediment weir apron cofferdam bulkhead handrail anemometer standpipe")


def prompt(i):
    """A fresh, non-repeating body of `WIN` tokens whose first line keys the stream."""
    unit = "%s %d %d. " % (WORDS, i, sum(ord(c) for c in LABEL + str(i)))
    para = []
    n = 0
    k = 0
    while n < WIN:
        line = " ".join(WORDS[(j + k * 3 + i) % len(WORDS)] for j in range(9))
        line = "%d %s %s%d; " % (k * 97 + i, line, unit, k)
        n += len(line) / CHARS
        para.append(line)
        k += 1
    body = "".join(para)[: int(WIN * CHARS)]
    return "case %s stream %d\n%s\nList the numbered items in this passage, one line each." % (
        LABEL, i, body)


def fire(i, out):
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt(i)}],
            "max_tokens": GEN, "temperature": 0}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json",
                                          "authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=5400) as r:
            json.loads(r.read().decode("utf-8", "replace"))
        out[i] = {"ok": True, "wall": round(time.time() - t0, 1)}
    except Exception as e:                                  # noqa: BLE001
        out[i] = {"ok": False, "err": "%s: %s" % (type(e).__name__, e),
                  "wall": round(time.time() - t0, 1)}


def log_lines():
    if not LOG:
        return []
    try:
        return subprocess.run(["tail", "-c", str(4 << 20), LOG], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE).stdout.decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def main():
    before = len(log_lines())
    t0 = time.time()
    out = {}
    threads = [threading.Thread(target=fire, args=(i, out)) for i in range(C)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.time() - t0

    rows = []
    for line in log_lines()[before:]:
        if "request done" not in line:
            continue
        m = DONE.search(line)
        if m:
            v = [float(x) if x else 0.0 for x in m.groups()]
            rows.append((int(v[0]), int(v[1]), int(v[2]), v[3], v[4], v[5]))
    done = [r for r in rows if r[0] >= WIN * 0.9]
    agg = sum(r[5] for r in done)
    cold = sum(1 for r in done if r[1] == 0)
    prompt_new = sum(r[0] - r[1] for r in done)
    pf = sum(r[4] for r in done)
    print(json.dumps({
        "label": LABEL, "C": C, "win": WIN, "gen": GEN, "wall_s": round(wall, 1),
        "requests_ok": sum(1 for v in out.values() if v["ok"]),
        "logged": len(done), "cold": cold,
        "agg_tok_s": round(agg, 1) if agg else None,
        "per_stream_p50": (round(sorted(r[5] for r in done)[len(done) // 2], 1) if done else None),
        "per_stream_min": (round(min(r[5] for r in done), 1) if done else None),
        "pp_tok_s": round(prompt_new / pf, 0) if pf else None,
        "decode_wall_s": round(wall - pf / max(C, 1), 1),
        "errs": [v.get("err") for v in out.values() if not v["ok"]][:2],
    }))


if __name__ == "__main__":
    main()
