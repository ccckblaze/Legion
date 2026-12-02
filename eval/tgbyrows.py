#!/usr/bin/env python3
"""Decode rate against the rows that shared the window, from `request done` alone.

#459.22 can say a 4-row window is worth 72.9-77.4 tok/s and a solo row 35.4, but the ladder's
tg is one number per row while the row's company changes moment to moment. This attributes each
row to the mean number of *other* rows co-decoding inside its own interval (the engine's interval,
from end - completion_tokens/decode_tok_s), so the marginal cost of a row falls out of boots that
already happened, no new binary needed. `ms/row-step` is 1000/tg: the window's step time, since one
step emits one token for every row in it. The slope of that against co-rows is what any
window-shape prescription has to beat, and its intercept is the cost of the window itself.

Not a substitute for the step-level ledger (`eval/winstats.py` needs the decode-step lines): a row
averaged over 12 s of co-decoding hides whether the company was constant. It is the cheap version,
and it is the one that prices boots already on disk.

usage: tgbyrows.py <log> [...] [--min-ptok N] [--min-ctok N]
"""
import datetime
import re
import statistics as st
import sys

LINE = re.compile(r"^(\S+)\s+INFO request done (.*)$")
KV = re.compile(r"(\w+)=([\d.eE+-]+)")


def rows_of(path, min_ptok, min_ctok):
    out = []
    for raw in open(path, "rb"):
        m = LINE.match(raw.decode("utf-8", "replace").strip())
        if not m:
            continue
        d = dict(KV.findall(m.group(2)))
        try:
            ptok, ctok, tg = float(d["prompt_tokens"]), float(d["completion_tokens"]), float(d["decode_tok_s"])
        except (KeyError, ValueError):
            continue
        if ptok < min_ptok or ctok < min_ctok or tg <= 0:
            continue
        end = datetime.datetime.strptime(m.group(1)[:26], "%Y-%m-%dT%H:%M:%S.%f")
        start = end - datetime.timedelta(seconds=ctok / tg)
        out.append({"start": start, "end": end, "tg": tg, "ms": 1000.0 / tg, "ptok": ptok})
    return out


def company(rows, r):
    """Mean number of other rows decoding inside r's interval, weighted by time."""
    pts = sorted({p for q in rows for p in (q["start"], q["end"]) if q["start"] < r["end"] and q["end"] > r["start"]})
    pts = [p for p in pts if r["start"] <= p <= r["end"]]
    if len(pts) < 2:
        return 0.0
    acc = 0.0
    span = (r["end"] - r["start"]).total_seconds()
    for a, b in zip(pts, pts[1:]):
        n = sum(1 for q in rows if q is not r and q["start"] <= a and q["end"] >= b)
        acc += n * (b - a).total_seconds()
    return acc / span if span else 0.0


def main(paths, min_ptok, min_ctok):
    allrows = []
    for p in paths:
        rs = rows_of(p, min_ptok, min_ctok)
        for r in rs:
            r["co"] = company(rs, r)
        allrows.extend(rs)
        print("%s: %d rows" % (p, len(rs)))
    print("\n%6s %6s %8s %8s %8s" % ("co-rows", "n", "tg_med", "ms/step", "ms_p90"))
    buckets = {}
    for r in allrows:
        buckets.setdefault(int(round(r["co"])), []).append(r)
    fit_x, fit_y = [], []
    for b in sorted(buckets):
        g = buckets[b]
        ms = sorted(r["ms"] for r in g)
        print("%6d %6d %8.2f %8.2f %8.2f" % (
            b, len(g), st.median([r["tg"] for r in g]), st.median(ms), ms[int(0.9 * (len(ms) - 1))]))
        if len(g) >= 3:
            fit_x.append(float(b))
            fit_y.append(st.median(ms))
    if len(fit_x) >= 2:
        n = float(len(fit_x))
        mx, my = sum(fit_x) / n, sum(fit_y) / n
        den = sum((x - mx) ** 2 for x in fit_x)
        a = sum((x - mx) * (y - my) for x, y in zip(fit_x, fit_y)) / den if den else 0.0
        print("\nslope %.2f ms per co-decoding row, intercept %.1f ms (1 row pays %.1f ms => %.1f tok/s)" % (
            a, my - a * mx, my + a, 1000.0 / (my + a)))
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    mp, mc = 200_000.0, 50.0
    for a in sys.argv[1:]:
        if a.startswith("--min-ptok="):
            mp = float(a.split("=")[1])
        elif a.startswith("--min-ctok="):
            mc = float(a.split("=")[1])
    sys.exit(main(args, mp, mc))
