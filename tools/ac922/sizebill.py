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

# Why a request stopped being schedulable is the thing a size-aware pool would have to change.
# `last_wait` names the resource it last failed on and pop/place split the wait between "never
# picked" and "picked but not placed". `pop` is a union of three gates (window budget, prefix
# yield, hydration pass), so the two are joined here instead of adding a counter to the engine:
# the yield line prints the same `prompt=` as the waited line, and the waited line carries
# `hydrated=`, which together leave the budget share as the remainder.
ADMIT = re.compile(
    r"admission waited queue_ms=([\d.]+) pop_ms=([\d.]+) place_ms=([\d.]+).*?"
    r"last_wait=\"([^\"]*)\" hydrated=(\w+) prompt=(\d+)")
YIELD = re.compile(r"admission: yielding the window to a sibling's prefix prompt=(\d+)")
HYD = re.compile(r"(\d{4}-\d\d-\d\dT[\d:.]+Z).*hydrat\w*[ =:]?.*prompt=(\d+)")
# From `cb0dec6` the engine bills the five pop-side stops itself, one INFO per second while
# anything landed. When these lines exist the join below is a cross-check, not the attribution.
LEDGER = re.compile(r"admission ledger block_budget=(\d+) block_park=(\d+) block_hydrate=(\d+)"
                    r" stop_prefill_slots=(\d+) stop_max_seqs=(\d+)")
TS = re.compile(r"^(\d{4}-\d\d-\d\dT[\d:.]+)Z")
BANDS = [(0, 16384, "<16K"), (16384, 65536, "16-64K"), (65536, 163840, "64-160K"), (163840, 1 << 60, ">=160K")]


def epoch(stamp):
    """Log stamps are UTC. The struct_time from strptime goes through calendar.timegm; a
    DST-naive local-timegm shortcut would shift every window by hours and mis-join the lines."""
    import calendar
    import time
    head = stamp[:19]
    # Engine lines carry an ISO stamp; the ggml/CUDA chatter in the same file does not, and
    # paying an exception per line to find that out is slower than the test.
    if len(head) < 19 or head[4] != "-" or head[10] != "T" or not head[0].isdigit():
        return None
    try:
        return calendar.timegm(time.strptime(head, "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def pct(vals, p):
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[min(len(s) - 1, int(round((len(s) - 1) * p)))]


def bill(path):
    rows = []
    admits = []
    yields = []
    led = [0] * 5
    for line in open(path, errors="ignore"):
        t = epoch(line)
        m = DONE.search(line)
        if m:
            rows.append(tuple(int(x) if i < 3 else float(x) for i, x in enumerate(m.groups())))
            continue
        a = ADMIT.search(line)
        if a:
            admits.append((float(a.group(1)), float(a.group(2)), float(a.group(3)), a.group(4),
                           a.group(5), int(a.group(6)), t))
            continue
        y = YIELD.search(line)
        if y:
            yields.append((t, int(y.group(1))))
        l = LEDGER.search(line)
        if l:
            for i in range(5):
                led[i] += int(l.group(i + 1))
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
            # Only `pop` needs splitting, and only its wait seconds matter for the sizing call:
            # a wait explained by a prefix yield or an in-flight hydration is the engine choosing
            # reuse over admission, which no accounting change would remove.
            gate = {"yield": [0.0, 0], "hydrate": [0.0, 0], "budget": [0.0, 0]}
            for q, pop, place, why, hyd, pr, tt in ad:
                if why != "pop":
                    continue
                key = "budget"
                if hyd == "true":
                    key = "hydrate"
                for yt, yp in yields:
                    if yp == pr and tt is not None and yt is not None and \
                            tt - q / 1000.0 - 2.0 <= yt <= tt + 2.0:
                        key = "yield"
                        break
                gate[key][0] += q / 1000.0
                gate[key][1] += 1
            print("              pop-side wait split: " + " | ".join(
                "%s n=%d %.1fs" % (k, v[1], v[0]) for k, v in sorted(gate.items(), key=lambda kv: -kv[1][0])))
    if yields:
        print("   window yielded to a sibling prefix: %d events" % len(yields))
    if any(led):
        print("   admission ledger totals (engine-named): budget=%d park=%d hydrate=%d"
              " stop_prefill_slots=%d stop_max_seqs=%d" % tuple(led))
    else:
        print("   admission ledger: none in this log (boot predates cb0dec6 - the pop-side"
              " split above is the residual join, and its `budget` column is unconfirmed)")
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
