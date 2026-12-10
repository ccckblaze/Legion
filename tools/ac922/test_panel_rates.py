#!/usr/bin/env python3
"""Self-test for the panel's rate rulers (Win / WinRatio / req_stats / acceptance_window).

Why this exists: the engine's token counters and its ITL/TTFT summaries step only when a
request *finishes*.  A one-tick slope of such a counter is a spike train sitting on zero,
which is the bug that made a full-speed box print "0.0 tok/s" and one 25 s straggler print
"25733 ms" of ITL.  The windowed estimators are the fix, and they are exactly the kind of
arithmetic a later edit breaks quietly, so the traffic shape is pinned here as a test.

Run:  python3 tools/ac922/test_panel_rates.py        (stdlib only, python 3.6+)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perf_panel as P                                        # noqa: E402

FAILS = []


def check(name, got, want, tol=1e-6):
    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
        ok = abs(got - want) <= tol
    else:
        ok = got == want
    print("  %-32s %s   got=%s want=%s" % (name, "ok" if ok else "FAIL", got, want))
    if not ok:
        FAILS.append(name)


def pulse_win():
    """800 tokens finish at t=100, 1200 more at t=130; a 60 s window, 1 s ticks."""
    w = P.Win(60)
    marks = {100: 800.0, 130: 1200.0}
    total = 0.0
    out = {}
    for t in range(0, 201):
        total += marks.get(t, 0.0)
        w.add(float(t), total)
        if t in (101, 131, 170, 200):
            out[t] = (w.slope(), w.events())
    check("burst survives as a rate", out[101][0], 800.0 / 61.0)
    check("and names its sample", out[101][1], 800)
    # Both bursts are inside the 71..131 window, so the window rate is their sum: this is
    # what "aggregate over the last minute" has to mean when completions arrive in batches.
    check("two bursts add up in window", out[131][0], 2000.0 / 61.0)
    check("window counts both", out[131][1], 2000)
    check("first burst aged out", out[170][0], 1200.0 / 61.0)
    check("leaving one burst", out[170][1], 1200)
    check("quiet tail reads zero", out[200][0], 0.0)
    check("quiet tail has no events", out[200][1], 0)
    fresh = P.Win(60)
    fresh.add(0.0, 5.0)
    check("one sample is unknown", fresh.slope(), None)


def idle_win():
    """Minutes of decoding with nothing finishing: zero over the window, not a hole."""
    w = P.Win(60)
    for t in range(0, 61):
        w.add(float(t), 1000.0)
    check("quiet window is zero", w.slope(), 0.0)
    check("quiet window has events", w.events(), 0)


def reset_win():
    """Engine restart mid-window: a counter going backwards must never reach the chart."""
    w = P.Win(60)
    for t in range(0, 40):
        w.add(float(t), float(t * 10))
    w.h.clear()                     # what collect_once does when it sees a decrease
    w.add(40.0, 3.0)
    check("cleared window unknown", w.slope(), None)
    w.add(41.0, 9.0)
    check("reseed gives a slope", w.slope(), 6.0)


def ratio_win():
    """ITL summary: one 25.733 s straggler at t=40, then a 90 ms request at t=70."""
    r = P.WinRatio(60)
    s = c = 0.0
    out = {}
    for t in range(0, 110):
        if t == 40:
            s, c = s + 25.733, c + 1
        if t == 70:
            s, c = s + 0.090, c + 1
        r.add(float(t), s, c)
        if t in (41, 71, 101):
            out[t] = r.mean()
    check("straggler alone is its mean", out[41][0], 25.733)
    check("straggler counted once", out[41][1], 1)
    check("mean spans both samples", out[71][0], (25.733 + 0.090) / 2)
    check("count follows events", out[71][1], 2)
    check("straggler leaves window", out[101][0], 0.090)
    check("only the live sample left", out[101][1], 1)
    e2 = P.WinRatio(60)
    e2.add(0.0, 1.0, 1)
    check("single sample unknown", e2.mean()[0], None)
    check("single sample uncounted", e2.mean()[1], 0)


def stats():
    now = 1000.0
    hist = [{"tg": v, "t": now - age} for v, age in
            ((30.0, 10), (2.0, 20), (0.4, 30), (12.0, 40), (9.0, 500))]
    st = P.req_stats(hist, "tg", 300, now)
    check("median of the live rows", st["med"], 7.0)
    check("old row dropped", st["n"], 4)
    check("spread reported", (st["lo"], st["hi"]), (0.4, 30.0))
    check("mean reported", st["mean"], (30.0 + 2.0 + 0.4 + 12.0) / 4)
    check("no rows is not a zero", (P.req_stats([], "tg", 300, now)["n"],
                                    P.req_stats([], "tg", 300, now)["med"]), (0, None))
    check("one-token rows excluded",
          P.req_stats([{"tg": 0.0, "t": now}], "tg", 300, now)["n"], 0)


def acceptance_gate():
    """A thin window withholds the ratio and prints the evidence instead."""
    # Integral deltas, because the real inputs are Prometheus counters: the printed
    # pair has to be the exact arithmetic behind the printed percentage.
    pts = [(float(i), 4.0 * i, 9.0 * i) for i in range(10)]      # 81 drafts, 36 accepted
    check("thin window withheld", P.acceptance_window(pts, 60.0, 100), (None, 81, 36))
    check("floor passed gives ratio", P.acceptance_window(pts, 60.0, 5), (4 / 9, 81, 36))
    check("single point unknown", P.acceptance_window(pts[:1], 60.0, 5), (None, None, None))
    ratio, dd, aa = P.acceptance_window(pts, 60.0, 5)
    check("ratio is counts", abs(ratio - aa / dd) < 1e-9, True)
    check("counts are integers", (isinstance(dd, int), isinstance(aa, int)), (True, True))


def main():
    for fn in (pulse_win, idle_win, reset_win, ratio_win, stats, acceptance_gate):
        print("-- " + fn.__name__)
        fn()
    print("\n%s" % ("RATES-OK" if not FAILS else "RATES-FAIL: " + ", ".join(FAILS)))
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
