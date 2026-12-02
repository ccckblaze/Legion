"""Mine the cold-prefill unit rate out of ordinary engine logs (no bench, no load).

Every `request done` line carries prompt_tokens, cached_tokens and prefill_seconds, so a cold prompt
(cached_tokens below a block, tokens worth reading) prices the prefill pipeline at
tokens / prefill_seconds.  Bucketing by prompt size separates the fixed part of a step from the
marginal rate, which is the number the mixed-shape band is priced with.

usage: pfrate.py LOG [LOG ...]
"""

import os
import re
import statistics
import sys

LINE = re.compile(r"prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
                  r".*?seconds=([\d.]+) prefill_seconds=([\d.]+)")
MIN = int(os.environ.get("PR_MIN", "4096"))
FLOOR = float(os.environ.get("PR_FLOOR", "1.5"))
BANDS = [(4096, 8192), (8192, 16384), (16384, 40000), (40000, 100000), (100000, 10 ** 9)]


def rate_of(path):
    out = []
    for line in open(path, errors="ignore"):
        m = LINE.search(line)
        if not m:
            continue
        p, c, _, _, pf = (int(m.group(1)), int(m.group(2)), int(m.group(3)),
                          float(m.group(4)), float(m.group(5)))
        cold = p - c
        if p >= MIN and cold >= FLOOR * max(p * 0.5, 1) and pf > 0.2:
            out.append((p, cold, pf))
    return out


def gib(x):
    return x / 1024.0 ** 3


for path in sys.argv[1:]:
    rows = rate_of(path)
    print("== %s  cold prompts=%d" % (os.path.basename(path), len(rows)))
    if not rows:
        continue
    tot_t = sum(r[1] for r in rows)
    tot_s = sum(r[2] for r in rows)
    print("   overall: %.2f M cold tokens / %.0f s = %.0f tok/s" % (gib(tot_t) * 1073.7, tot_s, tot_t / tot_s))
    for lo, hi in BANDS:
        b = [r for r in rows if lo <= r[0] < hi]
        if not b:
            continue
        med = statistics.median(r[1] / r[2] for r in b)
        p10 = sorted(r[1] / r[2] for r in b)[max(0, int(0.1 * len(b)))]
        p90 = sorted(r[1] / r[2] for r in b)[min(len(b) - 1, int(0.9 * len(b)))]
        print("   %6d-%-7d n=%4d  median %5.0f tok/s  (p10 %5.0f p90 %5.0f)  mean size %6.0f"
              % (lo, hi, len(b), med, p10, p90, statistics.median(r[0] for r in b)))
