import json, sys, statistics as st
# nvan3.py - turn an nvsamp JSONL into the SM-busy answer: during the cold storm, is the device
# idle waiting for the host, or is compute interleaved with the copies?
#
# Counter semantics (src/hw/counters.rs:341-353): sm_busy_seconds and memory_busy_seconds are
# NVML's utilization percentages integrated over wall time, sampled_seconds is the same wall time.
# So (delta busy) / (delta sampled) is the fraction of that interval the device had work.
rows = [json.loads(l) for l in open(sys.argv[1])]
RX = "nvlink_rx_bytes"; SM = "sm_busy_seconds"; MB = "memory_busy_seconds"; SA = "sampled_seconds"
def gv(s, name):
    out = {}
    for k, v in s.items():
        if k.startswith("gpu|%s|" % name):
            out[k.rsplit('gpu="', 1)[1].rstrip('"')] = v
    return out
active = []   # (dt, rx list, sm list, mb list)
for a, b in zip(rows, rows[1:]):
    dt = b["t"] - a["t"]
    if dt <= 0.5:
        continue
    ra, rb = gv(a["s"], RX), gv(b["s"], RX)
    sma, smb = gv(a["s"], SM), gv(b["s"], SM)
    mba, mbb = gv(a["s"], MB), gv(b["s"], MB)
    saa, sab = gv(a["s"], SA), gv(b["s"], SA)
    if not rb or not smb:
        continue
    keys = sorted(rb)
    rx = [max(0.0, rb[k] - ra.get(k, 0)) / dt / 1e9 for k in keys]
    sm = []
    mb = []
    for k in keys:
        ds = sab.get(k, 0) - saa.get(k, 0)
        if ds <= 0:
            sm.append(float("nan")); mb.append(float("nan")); continue
        sm.append(max(0.0, smb[k] - sma.get(k, 0)) / ds)
        mb.append(max(0.0, mbb[k] - mba.get(k, 0)) / ds)
    active.append((b["t"], dt, rx, sm, mb, keys))
if not active:
    print("no active windows (no rx counters: was the arm booted with --hw-counters?)"); sys.exit(1)
def q(xs, p):
    xs = sorted(x for x in xs if x == x)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else float("nan")
print("windows: %d  span %.0f s" % (len(active), active[-1][0] - active[0][0]))
allrx = [x for _, _, rx, _, _, _ in active for x in rx]
allsm = [x for _, _, _, sm, _, _ in active for x in sm]
allmb = [x for _, _, _, _, mb, _ in active for x in mb]
print("nvlink rx GB/s per GPU : p50 %.1f p90 %.1f max %.1f" % (q(allrx, .5), q(allrx, .9), max(allrx)))
print("sm busy fraction       : p50 %.3f p90 %.3f max %.3f" % (q(allsm, .5), q(allsm, .9), max(allsm)))
print("mem busy fraction      : p50 %.3f p90 %.3f max %.3f" % (q(allmb, .5), q(allmb, .9), max(allmb)))
# Per window: how many of the cards had work at all, and the busiest card's fraction.
wmax = [max(sm) for _, _, _, sm, _, _ in active]
wsum = [sum(1 for x in sm if x > 0.10) for _, _, _, sm, _, _ in active]
print("busiest card per window: p50 %.3f p90 %.3f" % (q(wmax, .5), q(wmax, .9)))
print("cards busy >10%% per window: hist %s" % (sorted(set(wsum)),))
for n in sorted(set(wsum)):
    sel = [dt for _, dt, _, sm, _, _ in active if sum(1 for x in sm if x > 0.10) == n]
    print("   %d of %d cards busy: %d windows, %.0f s (%.0f%% of the sampled span)" % (
        n, len(wmax), len(sel), sum(sel), 100.0 * len(sel) / len(wsum)))
# Starved windows: nothing on any card. This is the host-wait signature.
starv = [dt for _, dt, _, sm, _, _ in active if max(sm) < 0.05]
tot = sum(dt for _, dt, _, _, _, _ in active)
print("starved windows (max sm busy <5%%): %d / %d, %.0f s of %.0f s (%.0f%%)" % (
    len(starv), len(active), sum(starv), tot, 100.0 * sum(starv) / tot))
# Cross-plot: busy fraction vs rx rate, bucketed, to see whether copies and compute overlap.
buckets = {}
for _, dt, rx, sm, _, _ in active:
    for x, y in zip(rx, sm):
        if y != y:
            continue
        k = min(9, int(x / 5))
        buckets.setdefault(k, []).append((x, y))
print("rx GB/s bucket -> sm busy fraction (n):")
for k in sorted(buckets):
    vs = [y for _, y in buckets[k]]
    print("   %2d-%2d GB/s: sm p50 %.3f mean %.3f (n=%d)" % (k * 5, k * 5 + 5, q(vs, .5), sum(vs) / len(vs), len(vs)))
