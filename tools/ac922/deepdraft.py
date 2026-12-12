#!/usr/bin/env python3.11
"""deepdraft.py - the boot assertion that would have caught #60.10b.

A draft gate set wrong is invisible to every quality gate we run: MTP verification is exact, so a
lane that stops drafting inside the deep band still passes det x3, the six fixtures, NIAH and
divprobe. Only throughput changes, and by the time a throughput number is collected the config is
already in production. So the drafting claim needs a performance assertion in the boot's acceptance
list, beside the quality ones.

One deep single-stream request, then read back both halves of the claim:

  1. the window drafts: `decode step timing` for the span carries `rows=1 verify=true`
     (`rows = decoding.len()` at `src/engine/lm.rs:10687`, `verify = plan.verify`, which is
     `n_tok > 1` at `src/engine/lm.rs:10796`);
  2. the drafts pay: tokens per step = tg * step_ms / 1000 is above `--min-tps`.

A lane failing (1) has a depth or a batch gate firing; one that passes (1) and fails (2) is drafting
at a depth where the verify rows cost more than they save - the trade `src/spec/adaptive.rs:43`
warns about, which is worth a number rather than a guess.

usage: deepdraft.py [--log PATH] [--window N] [--gen N] [--min-tg F] [--min-tps F]
env:   LB_URL (default http://127.0.0.1:8090), LB_API_KEY, LB_MODEL
exit:  0 pass, 1 fail (the verdict line says which)
"""

import json
import os
import random
import re
import statistics
import sys
import time
import urllib.request

LOGS = "/data/work/legion/logs"
WORD = ("harbor lighthouse keeper fog signal rotation mirror lantern tide chart bearing channel "
        "buoy dredge breakwater beacon vessel manifest pilot anchorage current squall compass "
        "chronometer sounding ledger semaphore jetty gangway capstan halyard ballast "
        "stern tack gybe reckoning transit azimuth deviation variation isobath shoal reef "
        "kelp gull tern cormorant buoyage cardinal lateral conjunction meridian latitude "
        "longitude equator tropic polar circle granite basalt sediment strata fault bedding "
        "aquifer moraine delta estuary marsh peat humus loam clay silt sand gravel").split()


def opts(argv):
    o = {"window": 260076, "gen": 256, "min_tg": 30.0, "min_tps": 1.4, "log": ""}
    i = 0
    while i < len(argv):
        key = argv[i].lstrip("-").replace("-", "_")
        if key not in o:
            raise SystemExit("unknown option --" + key.replace("_", "-"))
        o[key] = argv[i + 1] if key == "log" else type(o[key])(argv[i + 1])
        i += 2
    return o


def prompt_tokens(n, seed):
    """About `n` tokens of fresh prose: ~3.262 characters per token on this tokenizer, and a new
    seed each run so the conv-tier cannot answer it from an earlier boot (#60.10e)."""
    rng = random.Random(seed)
    out = []
    # A running total, not a fresh `sum()` per iteration: the quadratic form spent 7 minutes on one
    # 260K prompt on the AC922 without ever sending a request (#60.10g - /v1/stats showed
    # prefilling=0 while this script was still building its argument).
    total = 0
    target = n * 3.262
    while total < target:
        w = rng.choice(WORD)
        out.append(w)
        total += len(w) + 1
    rng.shuffle(out)
    return " ".join(out)


def newest_log():
    names = [f for f in os.listdir(LOGS) if f.startswith("legion-")]
    return os.path.join(LOGS, max(names, key=lambda f: os.path.getmtime(os.path.join(LOGS, f))))


def main():
    o = opts(sys.argv[1:])
    base = os.environ.get("LB_URL", "http://127.0.0.1:8090")
    key = os.environ.get("LB_API_KEY", "")
    model = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
    log = o["log"] or newest_log()

    body = json.dumps({
        "model": model,
        "messages": [{"role": "user",
                      "content": prompt_tokens(o["window"], int(time.time()))
                      + "\n\nReply with the single word: ready"}],
        "max_tokens": o["gen"],
        "temperature": 0,
    }).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + key})
    size0 = os.path.getsize(log)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        r.read()
    wall = time.time() - t0
    time.sleep(2)

    with open(log, "r", errors="replace") as f:
        f.seek(size0)
        text = f.read()

    done = [l for l in text.splitlines() if "request done" in l]
    if not done:
        print("DEEPDRAFT-FAIL no `request done` appended to %s" % os.path.basename(log))
        return 1
    m = re.search(r"prompt_tokens=(\d+) cached_tokens=(\d+).*?seconds=[\d.]+ "
                  r"prefill_seconds=([\d.]+) decode_tok_s=([\d.]+)", done[-1])
    if not m:
        print("DEEPDRAFT-FAIL unparsed `request done`: " + done[-1][:200])
        return 1
    ptok, cached, pf, tg = (int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4)))

    deep = [(v, float(ms)) for rows, v, ms in
            re.findall(r"rows=(\d+) verify=(true|false) step_ms=([\d.]+)", text) if rows == "1"]
    n_true = sum(1 for v, _ in deep if v == "true")
    ms = [x for v, x in deep if v == "true"] or [x for _, x in deep]
    p50 = statistics.median(ms) if ms else 0.0
    tps = tg * p50 / 1000.0 if p50 else 0.0

    print("deepdraft log=%s window=%d gen=%d wall=%.1fs" % (os.path.basename(log), o["window"],
                                                             o["gen"], wall))
    print("  prompt=%d cached=%d prefill_s=%.1f decode_tok_s=%.2f" % (ptok, cached, pf, tg))
    print("  single-row decode steps: verify=true %d / verify=false %d, step_ms p50 %.2f, "
          "tokens per step %.2f" % (n_true, len(deep) - n_true, p50, tps))

    fails = []
    if tg < o["min_tg"]:
        fails.append("tg %.2f < %.2f" % (tg, o["min_tg"]))
    if not deep:
        fails.append("no single-row decode steps sampled (is LEGION_DECODE_TIMING on?)")
    elif n_true * 2 < n_false:
        fails.append("the deep window is not drafting (verify=true %d vs false %d): a depth or "
                     "batch gate is firing" % (n_true, len(deep) - n_true))
    elif tps < o["min_tps"]:
        fails.append("drafts do not pay at this depth: %.2f tokens/step < %.2f"
                     % (tps, o["min_tps"]))
    if fails:
        print("DEEPDRAFT-FAIL " + "; ".join(fails))
        return 1
    print("DEEPDRAFT-OK tg=%.2f tokens/step=%.2f drafting=%d/%d" % (tg, tps, n_true, len(deep)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
