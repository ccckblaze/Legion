#!/usr/bin/env python3
"""budgetreplay.py <log> [log ...] [--max-tokens N] [--budget T] - stall from a reservation, or from the footprint?

`--resident-window-budget` charges an incoming row `min(prompt + max_tokens, ctx)` (lm.rs:8011).
Under `--default-max-tokens 32768` (the anti-truncation setting) a 108-token follow-up reserves
32876 window tokens and a 55K row reserves 88090, while what it ever holds is prompt + generated.
sizebill put the mixed-traffic waits on that gate; this replays the resident sum at each waiting
request's admission instant under both charges and counts the waits the honest charge removes.

A row occupies the window from the moment it is placed to its `request done` stamp. Placement is
`done - (seconds - queue_ms)`: `seconds` is the whole turn and `queue_ms` the part before it ran.
"""
import re
import sys

DONE = re.compile(
    r"request done.*?prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
    r".*?queue_ms=([\d.]+).*?seconds=([\d.]+)")
ADMIT = re.compile(
    r"admission waited queue_ms=([\d.]+) pop_ms=([\d.]+) place_ms=([\d.]+).*?"
    r"last_wait=\"([^\"]*)\" hydrated=(\w+) prompt=(\d+)")
BUDGET_ON = re.compile(r"budget=(\d+) starve_s=(\d+)")
TS = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)")
CTX = 262144


def epoch(stamp):
    import calendar
    import time
    return calendar.timegm(time.strptime(stamp[:19], "%Y-%m-%dT%H:%M:%S"))


def replay(path, default_max_tokens, budget_override):
    rows = []
    waits = []
    budget = budget_override
    for line in open(path, errors="ignore"):
        m = TS.match(line)
        t = epoch(m.group(1)) if m else None
        d = DONE.search(line)
        if d and t:
            pr, cached, comp, q_ms, secs = (float(d.group(i)) for i in range(1, 6))
            rows.append((t - secs + q_ms / 1000.0, t, pr, comp))
            continue
        a = ADMIT.search(line)
        if a and t:
            waits.append((t, float(a.group(1)), int(a.group(6)), a.group(4)))
            continue
        b = BUDGET_ON.search(line)
        if b and budget is None:
            budget = int(b.group(1))
    print("== %s  rows=%d waited=%d budget=%s  charge=max_tokens+%d" % (
        path, len(rows), len(waits), budget, default_max_tokens))
    if not waits or not budget:
        print("   nothing to replay")
        return
    pops = [w for w in waits if w[3] == "pop"]
    removed = []
    for wt, q_ms, pr, why in pops:
        at = wt - q_ms / 1000.0
        nom = real = 0.0
        n_live = 0
        for start, end, p, c in rows:
            if start <= at <= end:
                n_live += 1
                nom += min(p + default_max_tokens, CTX)
                real += p + c
        fits_nom = nom <= budget
        fits_real = real <= budget
        if not fits_nom and fits_real:
            removed.append((q_ms / 1000.0, pr, nom, real, n_live))
        print("   %6.1fs wait  prompt=%7d  live_rows=%2d  nominal=%6.0fK real=%6.0fK  %s" % (
            q_ms / 1000.0, pr, n_live, nom / 1000.0, real / 1000.0,
            "gate was the reservation" if (removed and removed[-1][1] == pr and removed[-1][0] == q_ms / 1000.0)
            else ("fits anyway" if fits_nom else "genuinely full")))
    print("   reservation-only stalls: %d of %d pop waits, %.1f s of queue (%.0f%% of pop-wait seconds)" % (
        len(removed), len(pops), sum(r[0] for r in removed),
        100.0 * sum(r[0] for r in removed) / max(1e-9, sum(w[1] / 1000.0 for w in pops))))
    if removed:
        print("   biggest: " + ", ".join("%.0fs/%dp" % (r[0], r[1]) for r in sorted(removed, reverse=True)[:3]))


mt, bud, logs = 32768, None, []
argv = sys.argv[1:]
i = 0
while i < len(argv):
    if argv[i] == "--max-tokens":
        mt = int(argv[i + 1]); i += 2
    elif argv[i] == "--budget":
        bud = int(argv[i + 1]); i += 2
    else:
        logs.append(argv[i]); i += 1
for path in logs:
    replay(path, mt, bud)
