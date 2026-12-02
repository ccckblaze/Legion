#!/usr/bin/env python3
"""One-line ledger for a revival arm: how fast the cold tier revived, and how many rows missed.

AC922 #459.32 priced the mechanism on real traffic: 98 hydrate uploads moved 24,286 MiB in
1239 s (19.6 MiB/s) while each upload itself runs at 3.8 GB/s, and 10/22 deep rows came back with
`cached_tokens=0`. A revival's wall is trips x step period (#459.24), so an arm that lifts the
per-step allowance has to be read on BOTH halves - the upload cadence and the miss count - or it
will look green on a boot where nothing actually revived.

Rows are the deep ones only (prompt >= 32768): short rows never touch the cold tier, and mixing
them in dilutes the miss ratio towards zero.

The storm's shape is read as a SLOPE, not a mean (#459.32): rows that arrive together but enter
~100 s apart end their 2048 tokens at 2.5 versus 9.3 tok/s, so `tg` rises with admission time
while every row still finishes in the same window. A slope near zero with the same window end
means the cold prefill band no longer costs the early rows their decode - which is the pass
condition for the layer-0 shape tickets, and it cannot be seen in any aggregate.

CALIBRATION (2026-12-02, 20 historical boots): `tg_slope_per_100s` MUST be read with
`admit_spread_s`. A warm boot whose five rows all enter within a couple of seconds divides by a
near-zero spread and prints a slope of 24-34 while `tg_ratio` sits at 1.01 - a big slope there is
a unit artifact, not a band. The storm boots are slope 1.6-5.0 with ratio 6.3-19.5. So the pass
condition for a shape ticket is **ratio towards 1**, with `tg_span_predicted` (slope x spread) as
the sanity check that the two agree; `tg_r` only says the trend is monotone, which it is (0.99+)
in every regime and therefore discriminates nothing on its own.

Usage: python3 revivehit.py <log>
Prints one JSON object. Python 3.6 (no fromisoformat).
"""
import json
import re
import sys
from datetime import datetime

DEEP = 32768
UP = re.compile(r"conv tier: hydrate upload.*?blocks=(\d+)\s+mb=(\d+)\s+upload_ms=(\d+)")
REQ = re.compile(r"request done.*?prompt_tokens=(\d+)\s+cached_tokens=(\d+)")
NUM = re.compile(r"(\w+)=([0-9.]+)")


def stamp(line):
    return datetime.strptime(line[:23], "%Y-%m-%dT%H:%M:%S.%f")


def pct(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(len(s) * q))]


def r1(x):
    """Round, or stay None: a boot with only warmup uploads has an empty big-gap list, and the
    first version crashed there instead of reporting the arm as 'nothing revived'."""
    return None if x is None else round(x, 1)


def slope_pairs(req):
    """(admit_s, tg) for deep rows that carry a completion count, oldest arrival first."""
    out = []
    for d, p, c, comp, secs, q in req:
        if comp > 0 and secs > 0:
            out.append((d.timestamp() - secs, comp / secs, q))
    out.sort()
    if out:
        base = out[0][0]
        out = [(x - base, tg, q) for x, tg, q in out]
    return out


def pearson(xs, ys):
    n = float(len(xs))
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx <= 0 or syy <= 0:
        return None
    return sxy / (sxx ** 0.5 * syy ** 0.5)


def main():
    path = sys.argv[1]
    up, req = [], []
    with open(path, "r", errors="replace") as fh:
        for line in fh:
            if "conv tier: hydrate upload" in line:
                m = UP.search(line)
                if m:
                    up.append((stamp(line), int(m.group(1)), int(m.group(2)), int(m.group(3))))
            elif "request done" in line and "prompt_tokens=" in line:
                d = {k: float(v) for k, v in NUM.findall(line)}
                if d.get("prompt_tokens", 0) >= DEEP:
                    req.append((stamp(line), int(d["prompt_tokens"]), int(d.get("cached_tokens", 0)),
                                int(d.get("completion_tokens", 0)), d.get("seconds", 0.0),
                                d.get("queue_ms", 0.0) / 1000.0))
    out = {"log": path.rsplit("/", 1)[-1], "deep_rows": len(req)}
    if req:
        cold = [r for r in req if r[2] == 0]
        out["cold_rows"] = len(cold)
        out["cold_share"] = round(len(cold) / float(len(req)), 3)
        pairs = slope_pairs(req)
        xs = [p[0] for p in pairs]
        tg = [p[1] for p in pairs]
        if len(pairs) >= 3:
            n = float(len(pairs))
            mx, mt = sum(xs) / n, sum(tg) / n
            den = sum((x - mx) ** 2 for x in xs)
            out["tg_slope_per_100s"] = round(100.0 * sum((x - mx) * (t - mt)
                                                         for x, t in zip(xs, tg)) / den, 2)
            out["tg_r"] = pearson(xs, tg)
            out["tg_min"] = round(min(tg), 2)
            out["tg_max"] = round(max(tg), 2)
            out["tg_ratio"] = round(max(tg) / min(tg), 2)
            out["admit_spread_s"] = round(max(xs) - min(xs), 1)
            out["tg_span_predicted"] = round(out["tg_slope_per_100s"] * out["admit_spread_s"] / 100.0, 2)
        out["wall_p50_s"] = round(pct([r[4] for r in req], 0.5), 1)
        out["wall_p90_s"] = round(pct([r[4] for r in req], 0.9), 1)
        out["queue_hit_p50_s"] = r1(pct([r[5] for r in req if r[2] > 0], 0.5))
        out["queue_cold_p50_s"] = r1(pct([r[5] for r in cold], 0.5))
        out["starve_breaches"] = sum(1 for r in req if r[5] >= 599)
        toks = sum(r[3] for r in req)
        span = (max(r[0] for r in req) - min(r[0] for r in req)).total_seconds()
        out["row_span_s"] = round(span, 1)
        out["toks_per_s_over_span"] = round(toks / span, 1) if span > 0 else None
    if up:
        mb = sum(e[2] for e in up)
        secs = (up[-1][0] - up[0][0]).total_seconds()
        gaps = [(up[i][0] - up[i - 1][0]).total_seconds() for i in range(1, len(up))]
        big = [g for g, e in zip(gaps, up[1:]) if e[2] >= 200]
        out["uploads"] = len(up)
        out["upload_mb"] = mb
        out["upload_span_s"] = round(secs, 1)
        out["mean_mib_s"] = round(mb / secs, 1) if secs > 0 else None
        out["burst_mib_s"] = round(sum(e[2] for e in up if e[3] > 0) /
                                   (sum(e[3] for e in up if e[3] > 0) / 1000.0), 1)
        out["gap_p50_s"] = None if pct(gaps, 0.5) is None else round(pct(gaps, 0.5), 2)
        out["gap_p90_s"] = r1(pct(gaps, 0.9))
        out["gap_max_s"] = round(max(gaps), 1) if gaps else None
        out["gap_big_p90_s"] = r1(pct(big, 0.9))
        if not big:
            out["no_real_upload"] = True
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
