#!/usr/bin/env python3
"""Does the lane multiply? tg of every real request against how many streams decoded with it.

usage: tgcores.py <boot.log> [minutes]

A bench can only ask "what is the aggregate at C=n on a clean window". The log already contains
the answer for whatever traffic the box really got, and it is the number that matters: for every
request, its own decode interval is intersected with every other request's decode interval, giving
the time-weighted number of co-resident streams. Bucketing tg by that count shows whether the
engine multiplies (flat tg, aggregate grows with C), pays a fixed per-row cost (mild slope), or
splits one window (tg ~ 1/C). Prefill overlap is counted separately because that is the mixed-band
penalty, not a batching effect.

Reads the log only; no requests, no model text.
"""
import re
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

LOG = sys.argv[1]
MINUTES = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

DONE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\S*Z\s+INFO request done"
    r".*?prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+) queue_ms=([\d.]+)"
    r".*?seconds=([\d.]+) prefill_seconds=([\d.]+)(?: decode_tok_s=([\d.]+))?")


def main():
    recs = []
    for line in open(LOG, errors="ignore"):
        m = DONE.search(line)
        if m is None:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone(timedelta(0)))
        p, c, k = int(m.group(2)), int(m.group(3)), int(m.group(4))
        q, secs, pf = float(m.group(5)) / 1000.0, float(m.group(6)), float(m.group(7))
        tg = float(m.group(8) or 0.0)
        d = max(secs - pf, 0.0)
        if tg <= 0 or d <= 0:
            continue
        recs.append({"end": t, "d0": t - timedelta(seconds=d), "d1": t,
                     "p0": t - timedelta(seconds=secs), "p1": t - timedelta(seconds=d),
                     "tg": tg, "p": p, "c": c, "k": k, "d": d, "pf": pf, "q": q})
    if not recs:
        print("no usable request lines")
        return
    if MINUTES:
        floor = max(r["d1"] for r in recs) - timedelta(minutes=MINUTES)
        recs = [r for r in recs if r["d1"] >= floor]
    if len(recs) < 3:
        print(f"only {len(recs)} requests in the window; nothing to bucket")
        return

    def union(rs):
        """Wall seconds covered by at least one of these requests' decode intervals."""
        iv = sorted((r["d0"], r["d1"]) for r in rs)
        out = 0.0
        a, b = iv[0]
        for x, y in iv[1:]:
            if x > b:
                out += (b - a).total_seconds()
                a, b = x, y
            elif y > b:
                b = y
        return out + (b - a).total_seconds()

    for r in recs:
        ov = 0.0
        pf_ov = 0.0
        for o in recs:
            if o is r:
                continue
            a, b = max(r["d0"], o["d0"]), min(r["d1"], o["d1"])
            if b > a:
                ov += (b - a).total_seconds()
            a, b = max(r["d0"], o["p0"]), min(r["d1"], o["p1"])
            if b > a:
                pf_ov += (b - a).total_seconds()
        r["cores"] = ov / r["d"]
        r["pfcore"] = pf_ov / r["d"]

    span = union(recs)
    toks = sum(r["k"] for r in recs)
    print(f"window {span:.0f} s | requests {len(recs)} | tokens {toks} | "
          f"aggregate {toks / max(span, 1.0):.1f} tok/s over span")
    print("tg by time-weighted co-resident decode streams (real traffic, no bench):")
    print("  band        n | tg p50 | C_mean | ideal agg (tg x C) | measured agg over the band span")
    bands = [(0.0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 4.0), (4.0, 99.0)]
    for (lo, hi) in bands:
        sel = [r for r in recs if lo <= r["cores"] < hi]
        if len(sel) < 2:
            continue
        ts = sorted(r["tg"] for r in sel)
        p50 = ts[len(ts) // 2]
        cm = sum(r["cores"] for r in sel) / len(sel)
        # The denominator is the wall time these requests actually occupied, not the sum of their
        # own durations: overlapping spans would be counted once per stream and the aggregate would
        # come out as a per-stream rate.
        span_b = union(sel)
        print(f"  {lo:.1f}-{min(hi, 9):.1f}x {len(sel):4d} | {p50:5.1f} | {cm:5.2f}"
              f" | {p50 * cm:6.1f} | {sum(r['k'] for r in sel) / max(span_b, 1.0):6.1f}")
    print("efficiency: measured per-stream tg as a share of the C=1 band")
    base = [r["tg"] for r in recs if r["cores"] < 0.5]
    if base:
        b = sorted(base)[len(base) // 2]
        for (lo, hi) in bands:
            sel = [r for r in recs if lo <= r["cores"] < hi]
            if len(sel) < 2:
                continue
            ts = sorted(r["tg"] for r in sel)
            print(f"  {lo:.1f}-{min(hi, 9):.1f}x: tg {ts[len(ts) // 2]:5.1f} = {100.0 * ts[len(ts) // 2] / b:5.1f}% of solo"
                  f" | ideal-linear would be {100.0 / max((lo + min(hi, 9)) / 2, 1.0):.0f}%")
    by_depth = defaultdict(list)
    for r in recs:
        by_depth["<32K" if r["p"] < 32768 else "32K-128K" if r["p"] < 131072 else "128K+"].append(r)
    print("same table, split by the request's own depth (short turns are the usual victims):")
    for name in ("<32K", "32K-128K", "128K+"):
        sel = by_depth.get(name, [])
        if len(sel) < 2:
            continue
        ts = sorted(r["tg"] for r in sel)
        solo = [r["tg"] for r in sel if r["cores"] < 0.5]
        shared = [r["tg"] for r in sel if r["cores"] >= 1.5]
        print(f"  {name:9s} n={len(sel):3d} tg p50 {ts[len(ts) // 2]:5.1f}"
              f" | solo n={len(solo)} p50 {sorted(solo)[len(solo) // 2] if solo else 0:5.1f}"
              f" | >=1.5x n={len(shared)} p50 {sorted(shared)[len(shared) // 2] if shared else 0:5.1f}"
              f" | prefill overlap {(sum(r['pfcore'] for r in sel) / len(sel)):.2f}")


if __name__ == "__main__":
    main()
