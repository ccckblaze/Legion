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

# The engine already records why a request stopped being schedulable, which is the thing a
# size-aware pool would have to change. `last_wait` is the resource it last failed on and
# pop/place split the wait between "could not be placed in a batch" and "batched but not run".
ADMIT = re.compile(
    r"admission waited queue_ms=([\d.]+) pop_ms=([\d.]+) place_ms=([\d.]+).*?"
    r"last_wait=\"([^\"]*)\" hydrated=(\w+) prompt=(\d+)")
YIELD = re.compile(r"admission: yielding the window to a sibling's prefix prompt=(\d+)")
BANDS = [(0, 16384, "<16K"), (16384, 65536, "16-64K"), (65536, 163840, "64-160K"), (163840, 1 << 60, ">=160K")]


def pct(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((len(s) - 1) * p)))]


def bill(path):
    rows = []
    admits = []
    yields = []
    for line in open(path, errors="ignore"):
        m = DONE.search(line)
        if m:
            rows.append(tuple(int(x) if i < 3 else float(x) for i, x in enumerate(m.groups())))
            continue
        a = ADMIT.search(line)
        if a:
            admits.append((float(a.group(1)), float(a.group(2)), float(a.group(3)), a.group(4), a.group(5), int(a.group(6))))
            continue
        y = YIELD.search(line)
        if y:
            yields.append(int(y.group(1)))
    print("== %s  requests=%d" % (path, len(rows)))
    if not rows:
        return
    print("   band      n   prompt_med   cold_pf_med_s   queue_p50_s  queue_p90_s  queue_max_s  queue_sum_s  q>2s")
    for lo, hi, name in BANDS:
        sel = [r for r in rows if lo <= r[0] < hi]
        ad = [a for a in admits if lo <= a[5] < hi]
        if not sel:
            print("   %-9s %d" % (name, 0))
            continue
        cold = [r[5] for r in sel if r[1] * 2 < r[0]]
        q = [r[3] / 1000.0 for r in sel]
        p = [float(r[0]) for r in sel]
        print("   %-9s %2d   %9d   %13.1f   %11.2f   %10.2f   %10.2f   %10.1f   %d" % (
            name, len(sel), pct(p, 0.5), pct(cold, 0.5) if cold else float("nan"),
            pct(q, 0.5), pct(q, 0.9), max(q), sum(q), sum(1 for x in q if x > 2)))
        if ad:
            reasons = {}
            for a in ad:
                reasons[a[3]] = reasons.get(a[3], 0) + 1
            rs = " ".join("%s:%d" % (k, v) for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]))
            print("              waited(n=%d) pop_med=%.2fs place_med=%.2fs  last_wait[%s]" % (
                len(ad), pct([a[1] / 1000.0 for a in ad], 0.5),
                pct([a[2] / 1000.0 for a in ad], 0.5), rs))
    if yields:
        print("   window yielded to a sibling prefix: %d events" % len(yields))
    small = [r[3] / 1000.0 for r in rows if r[0] < 16384]
    big = sum(r[5] for r in rows if r[0] >= 163840)
    print("   small-request wait total = %.1f s; >=160K prefill engine time = %.1f s; ratio = %s" % (
        sum(small), big, ("%.2f" % (sum(small) / big)) if big else "n/a"))
    # The window budget charges prompt + max_tokens, so what it reserves is a promise,
    # not a measurement. If completions use a small slice of it, size-aware admission has real
    # slots to find; if they use nearly all of it, the budget is already honest and the pool is a
    # no-op with extra moving parts.
    gen = [float(r[2]) for r in rows]
    print("   generated tokens: p50=%.0f p90=%.0f max=%.0f  (nominal charge counts prompt+max_tokens)" % (
        pct(gen, 0.5), pct(gen, 0.9), max(gen) if gen else 0))
    for lo, hi, name in BANDS:
        sel = [r for r in rows if lo <= r[0] < hi]
        if sel:
            gsum = sum(float(r[2]) for r in sel)
            psum = sum(float(r[0]) for r in sel)
            print("   grow        %-9s generated=%.0f prompt=%.0f  growth=%.1f%% of prompt" % (
                name, gsum, psum, 100.0 * gsum / psum if psum else float("nan")))


for path in sys.argv[1:]:
    bill(path)
