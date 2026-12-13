import re, sys, glob, os, datetime
# Per boot: was there ever a second sequence being served at the same instant?
# From each `request done` line: end = log timestamp, start = end - seconds.
# The request mix (prompt sizes) separates "the engine never batches" from
# "the traffic was serial" - the two read the same in a throughput number.
pat = re.compile(r"(\w+)=([0-9.]+)")
def stamp(ln):
    try:
        return datetime.datetime.fromisoformat(ln[:26].replace("Z", "+00:00")).timestamp()
    except Exception:
        return None
print("%-40s %5s %7s %7s %8s %6s %7s %8s %8s" % (
    "boot", "reqs", "pt_max", "pt_med", "deep32K", "maxovl", "ovl2_s", "tg_aggr", "tg_dec"))
for p in sys.argv[1:]:
    iv = []
    for ln in open(p, errors="replace"):
        if "request done" not in ln:
            continue
        d = {k: float(v) for k, v in pat.findall(ln)}
        e = stamp(ln)
        if e is None or "seconds" not in d:
            continue
        iv.append((e - d["seconds"], e, d.get("completion_tokens", 0),
                   d.get("prefill_seconds", 0.0), d.get("prompt_tokens", 0)))
    if not iv:
        continue
    pts = sorted(x[4] for x in iv)
    ev = sorted([(x[0], 1) for x in iv] + [(x[1], -1) for x in iv])
    cur = mx = 0; prev = None; two = 0.0
    for t, d in ev:
        if prev is not None and cur >= 2:
            two += t - prev
        cur += d; mx = max(mx, cur); prev = t
    wall = max(x[1] for x in iv) - min(x[0] for x in iv)
    cts = sum(x[2] for x in iv)
    dec = sum(max(0.0, x[1] - x[0] - x[3]) for x in iv)
    print("%-40s %5d %7d %7.0f %8d %6d %7.0f %8.2f %8.2f" % (
        os.path.basename(p), len(iv), max(pts), pts[len(pts)//2],
        sum(1 for x in iv if x[4] >= 32768), mx, two,
        cts/max(1.0, wall), cts/max(1.0, dec)))
