#!/usr/bin/env python3
"""One production boot, bucketed by prompt depth: what the lane actually did, numbers only.

usage: logband.py <boot.log>
Reads only `request done` lines; prints no model text.
"""
import re, sys, statistics as st
from collections import defaultdict

LOG = sys.argv[1]
PAT = re.compile(
    r"prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+) queue_ms=([\d.]+)"
    r".*?seconds=([\d.]+) prefill_seconds=([\d.]+) decode_tok_s=([\d.]+)"
    r".*?decode_mem_roofline_pct=([\d.]+) decode_link_gb_s=([\d.]+)")
BANDS = [("<=16K", 0, 16384), ("16-64K", 16384, 65536), ("64-131K", 65536, 131072),
         ("131-200K", 131072, 200000), (">200K", 200000, 10 ** 9)]

g = defaultdict(list)
n = 0
for line in open(LOG, errors="replace"):
    if "request done" not in line:
        continue
    m = PAT.search(line)
    if not m:
        continue
    p, c, ct, q, secs, pf, tg, roof, link = (float(v) for v in m.groups())
    for name, lo, hi in BANDS:
        if lo <= p < hi:
            g[name].append((p, c, ct, q, secs, pf, tg, roof, link))
            n += 1
            break

print("parsed=%d" % n)
print("%-10s %5s %11s %9s %12s %12s %7s %7s %7s %9s" % (
    "band", "n", "med_prompt", "cache%", "med_queue_ms", "med_pf_s", "med_tg",
    "tg_p10", "roof%", "link_GB_s"))
for name, lo, hi in BANDS:
    r = g[name]
    if not r:
        continue
    tg = sorted(x[6] for x in r)
    print("%-10s %5d %11.0f %8.1f%% %12.1f %12.2f %7.1f %7.1f %6.1f%% %8.1f" % (
        name, len(r), st.median([x[0] for x in r]),
        100.0 * sum(x[1] for x in r) / max(1.0, sum(x[0] for x in r)),
        st.median([x[3] for x in r]), st.median([x[5] for x in r]),
        st.median(tg), tg[max(0, int(0.1 * len(tg)))],
        st.median([x[7] for x in r]), st.median([x[8] for x in r])))
