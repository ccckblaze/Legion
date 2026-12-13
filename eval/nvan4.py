import json, sys, statistics as st
# nvan4.py - attribute the measured-vs-required NVLink excess by link class, using /v1/stats'
# own per-GPU split (nvlink_cpu vs nvlink_peer) and the engine's legion_rx_bytes on each class.
rows = [json.loads(l) for l in open(sys.argv[1])]
THRESH = float(sys.argv[2]) if len(sys.argv) > 2 else 40.0   # GB/s aggregate => storm-active
def cls(r):
    d = {}
    for g in r["gpus"]:
        for k, v in g["links"].items():
            d[(g["index"], k)] = v
    return d
agg = {}
busy = []
for a, b in zip(rows, rows[1:]):
    dt = b["t"] - a["t"]
    if dt <= 0.5:
        continue
    ca, cb = cls(a), cls(b)
    tot = 0.0
    for (i, k), v in cb.items():
        tx0, rx0, lr0 = ca.get((i, k), (0, 0, 0))
        tx1, rx1, lr1 = v
        d_rx = max(0.0, rx1 - rx0) / dt / 1e9
        d_lr = max(0.0, lr1 - lr0) / dt / 1e9
        if d_rx < 0.2:
            continue
        s = agg.setdefault(k, [0.0, 0.0, 0])
        s[0] += d_rx; s[1] += d_lr; s[2] += 1
        if k == "nvlink_cpu":
            tot += d_rx
    busy.append((dt, [g.get("sm") for g in b["gpus"]], [g.get("mb") for g in b["gpus"]], tot))
print("per link class, storm-active deltas:")
for k, (rx, lr, n) in sorted(agg.items()):
    print("  %-12s measured rx %.0f GB/s-cum over %d windows (mean %.1f) | engine legion_rx mean %.1f | ratio %.3f" % (
        k, rx, n, rx / max(1, len(busy)), lr / max(1, len(busy)), rx / lr if lr else float("nan")))
act = [x for x in busy if x[3] >= 8.0]
print("windows with cpu-rx >= 8 GB/s: %d / %d, span %.0f s" % (len(act), len(busy), sum(d for d, _, _, _ in act)))
for name, idx in (("sm_busy_pct", 1), ("mem_busy_pct", 2)):
    flat = [v for _, s, m, _ in act for v in (s if idx == 1 else m) if v is not None]
    if flat:
        print("%s over active windows: p10 %.0f p50 %.0f p90 %.0f max %.0f (n=%d)" % (
            name, st.quantiles(flat, n=10)[0], st.median(flat), st.quantiles(flat, n=10)[8], max(flat), len(flat)))
    idle = [d for d, s, m, _ in act if max([x for x in (s if idx == 1 else m) if x is not None] or [0]) < 5]
    print("   windows where every card reports <%d%%: %d (%.0f s)" % (5, len(idle), sum(idle)))
# how often is exactly one card busy while others idle
cnt = {}
for d, s, m, tot in act:
    n = sum(1 for x in s if x and x >= 10)
    cnt[n] = cnt.get(n, 0) + d
print("active-window time by number of cards with sm>=10%%: %s" % ({k: round(v) for k, v in sorted(cnt.items())},))
