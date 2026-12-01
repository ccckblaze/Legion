#!/usr/bin/env python3
"""Per deep request: how many other streams shared its window, and what that cost it.

usage: deepprobe.py <boot.log> [min_prompt_tokens]

The ladder is only a defect if it tracks concurrency, so print the concurrency next to the
rate. `others` counts requests whose whole interval overlaps this one (from `seconds`, the
engine's own wall for that request). Numbers only, no model text.
"""
import re, sys, datetime as dt

LOG = sys.argv[1]
MINP = int(sys.argv[2]) if len(sys.argv) > 2 else 100000
PAT = re.compile(
    r"^(\S+)\s+INFO request done prompt_tokens=(\d+) cached_tokens=(\d+) "
    r"completion_tokens=(\d+) queue_ms=([\d.]+).*?seconds=([\d.]+) prefill_seconds=([\d.]+)"
    r" decode_tok_s=([\d.]+)")

ev = []
for line in open(LOG, errors="replace"):
    m = PAT.match(line)
    if not m:
        continue
    ts, p, c, ct, q, secs, pf, tg = m.groups()
    t0 = dt.datetime.strptime(ts[:26], "%Y-%m-%dT%H:%M:%S.%f")
    secs, pf, ct, p = float(secs), float(pf), int(ct), int(p)
    if ct < 8:
        continue
    ev.append([t0 - dt.timedelta(seconds=secs), t0, ct, secs, float(tg), p, int(c)])

deep = [e for e in ev if e[5] >= MINP]
print("prompt  ctok   tg  queue_s  pf_s  cache%  others")
for e in sorted(deep, key=lambda x: x[0]):
    others = sum(1 for f in ev if f is not e and f[0] < e[1] and f[1] > e[0])
    print("%6d %5d %5.1f %8.2f %5.2f %6.1f %6d" % (
        e[5], e[2], e[4], (e[1] - e[0]).total_seconds() - e[3], e[3],
        100.0 * e[6] / e[5], others))
by = {}
for e in deep:
    others = sum(1 for f in ev if f is not e and f[0] < e[1] and f[1] > e[0])
    by.setdefault(others, []).append(e[4])
print("tg by others-in-window: " + "  ".join(
    "%d:%s(n=%d)" % (k, "/".join("%.1f" % v for v in sorted(vs)), len(vs))
    for k, vs in sorted(by.items())))
