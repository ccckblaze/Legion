#!/usr/bin/env python3
"""sizebill.py <log> [log ...] - who waits, and how much, under the flat window budget.

The size-aware pool proposal (resident window accounting by real footprint instead of by nominal
window) only pays if small requests are actually being made to wait by large ones. This reads the
queue cost per prompt-size band straight out of `request done` lines, which carry queue_ms,
prefill_seconds and the prompt length, so the question is answerable without a lane.

Bands are token counts, not characters. cached_tokens is reported separately because a warm
request with a big prompt still costs little prefill, so its wait is a scheduling cost, not a
compute cost - the two need different fixes.
"""
import re
import sys

DONE = re.compile(
    r"request done.*?prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
    r".*?queue_ms=([\d.]+).*?seconds=([\d.]+) prefill_seconds=([\d.]+)")
BANDS = [(0, 16384, "<16K"), (16384, 65536, "16-64K"), (65536, 163840, "64-160K"), (163840, 1 << 60, ">=160K")]


def pct(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((len(s) - 1) * p)))]


def bill(path):
    rows = []
    for line in open(path, errors="ignore"):
        m = DONE.search(line)
        if m:
            rows.append(tuple(int(x) if i < 3 else float(x) for i, x in enumerate(m.groups())))
    print("== %s  requests=%d" % (path, len(rows)))
    if not rows:
        return
    print("   band      n   prompt_med   cold_pf_med_s   queue_p50_s  queue_p90_s  queue_max_s  queue_sum_s  q>2s")
    for lo, hi, name in BANDS:
        sel = [r for r in rows if lo <= r[0] < hi]
        if not sel:
            print("   %-9s %d" % (name, 0))
            continue
        cold = [r[5] for r in sel if r[1] * 2 < r[0]]
        q = [r[3] / 1000.0 for r in sel]
        p = [float(r[0]) for r in sel]
        print("   %-9s %2d   %9d   %13.1f   %11.2f   %10.2f   %10.2f   %10.1f   %d" % (
            name, len(sel), pct(p, 0.5), pct(cold, 0.5) if cold else float("nan"),
            pct(q, 0.5), pct(q, 0.9), max(q), sum(q), sum(1 for x in q if x > 2)))
    small = [r[3] / 1000.0 for r in rows if r[0] < 16384]
    big = sum(r[6] for r in rows if r[0] >= 163840)
    print("   small-request wait total = %.1f s; >=160K prefill engine time = %.1f s; ratio = %s" % (
        sum(small), big, ("%.2f" % (sum(small) / big)) if big else "n/a"))


for path in sys.argv[1:]:
    bill(path)
