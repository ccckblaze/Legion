import json, sys, statistics as st
# nvan5.py - split the storm's 5 s windows by what the engine says it was doing (prefill staged
# bytes moving / decode reading experts from host / decode-only idle), then report the NVML
# device-busy fraction in each bucket. This separates "device idle, waiting on the host" from
# "device executing, at low efficiency", which the aggregate 61% cannot.
rows = [json.loads(l) for l in open(sys.argv[1])]
def gv(s, name):
    out = {}
    for k, v in s.items():
        if k.startswith("gpu|%s|" % name):
            out[k.rsplit('gpu="', 1)[1].rstrip('"')] = v
    return out
def ek(s, ph, kd):
    for k, v in s.items():
        if k.startswith("engine|model_kind_bytes|") and ('phase="%s"' % ph) in k and ('kind="%s"' % kd) in k:
            return v
    return 0.0
buckets = {}
for a, b in zip(rows, rows[1:]):
    dt = b["t"] - a["t"]
    if dt <= 0.5:
        continue
    d_pf = max(0.0, ek(b["s"], "prefill", "staged") - ek(a["s"], "prefill", "staged")) / dt / 1e9
    d_dec_e = max(0.0, ek(b["s"], "decode", "experts_host") - ek(a["s"], "decode", "experts_host")) / dt / 1e9
    d_dec_kv = max(0.0, ek(b["s"], "decode", "kv_host") - ek(a["s"], "decode", "kv_host")) / dt / 1e9
    ra, rb = gv(a["s"], "nvlink_rx_bytes"), gv(b["s"], "nvlink_rx_bytes")
    sma, smb = gv(a["s"], "sm_busy_seconds"), gv(b["s"], "sm_busy_seconds")
    saa, sab = gv(a["s"], "sampled_seconds"), gv(b["s"], "sampled_seconds")
    if not rb or not smb:
        continue
    keys = sorted(rb)
    rx = [max(0.0, rb[k] - ra.get(k, 0)) / dt / 1e9 for k in keys]
    busy = []
    for k in keys:
        ds = sab.get(k, 0) - saa.get(k, 0)
        busy.append(max(0.0, smb[k] - sma.get(k, 0)) / ds if ds > 0 else float("nan"))
    if d_pf > 1.0:
        tag = "prefill active (>1 GB/s staged)"
    elif d_dec_e + d_dec_kv > 0.2:
        tag = "decode streaming host tiers"
    elif sum(rx) > 20.0:
        tag = "link busy, no booked bytes (unattributed)"
    else:
        tag = "quiet"
    buckets.setdefault(tag, []).append((dt, rx, busy, d_pf, d_dec_e + d_dec_kv))
def q(xs, p):
    xs = sorted(x for x in xs if x == x)
    return xs[min(len(xs) - 1, int(len(xs) * p))] if xs else float("nan")
print("%-40s %6s %8s   %s" % ("bucket", "n", "span s", "per-GPU sm busy p50/p90 | nvlink rx p50 GB/s"))
for tag, w in sorted(buckets.items(), key=lambda kv: -sum(x[0] for x in kv[1])):
    span = sum(x[0] for x in w)
    sm = [v for _, _, bs, _, _ in w for v in bs]
    rx = [v for _, r, _, _, _ in w for v in r]
    print("%-40s %6d %8.0f   %.3f / %.3f | %.1f" % (tag, len(w), span, q(sm, .5), q(sm, .9), q(rx, .5)))
    print("      booked GB/s mean: prefill-staged %.1f  decode-host %.1f ; idle-card windows (all sm<5%%): %d" % (
        sum(x[3] for x in w) / len(w), sum(x[4] for x in w) / len(w),
        sum(1 for _, _, bs, _, _ in w if max(bs) < 0.05)))
