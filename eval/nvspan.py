import json, sys
# nvspan.py - whole-span ratio: NVML nvlink_rx deltas against the engine's own booked link bytes.
# Per-window ratios are not trustworthy: the engine books bytes when a step closes, and a cold
# storm's step is 6-9 s against a 5 s scrape, so some windows legitimately show 0 booked.
rows = [json.loads(l) for l in open(sys.argv[1])]
def gv(s, name):
    o = {}
    for k, v in s.items():
        if k.startswith("gpu|%s|" % name):
            o[k.rsplit('gpu="', 1)[1].rstrip('"')] = v
    return o
def kb(s, ph, kd):
    for k, v in s.items():
        if k.startswith("engine|model_kind_bytes|") and ('phase="%s"' % ph) in k and ('kind="%s"' % kd) in k:
            return v
    return 0.0
a, b = rows[0], rows[-1]
span = b["t"] - a["t"]
if span <= 0:
    sys.exit("single sample")
keys = gv(b["s"], "nvlink_rx_bytes")
rx = sum(max(0.0, keys[k] - gv(a["s"], "nvlink_rx_bytes").get(k, 0)) for k in keys) / 1e9
tx = sum(max(0.0, gv(b["s"], "nvlink_tx_bytes")[k] - gv(a["s"], "nvlink_tx_bytes").get(k, 0)) for k in keys) / 1e9
sb = sum(max(0.0, kb(b["s"], "prefill", "staged") - kb(a["s"], "prefill", "staged")) for _ in [0]) / 1e9
groups = {
    "staged+experts_host+kv_host": ("staged", "experts_host", "kv_host"),
    "+weights_host": ("staged", "experts_host", "kv_host", "weights_host"),
}
print("%s: span %.0f s, NVML rx %.0f GB (%.1f GB/s agg / %.1f per card), tx %.0f GB" % (
    sys.argv[1], span, rx, rx / span, rx / span / max(1, len(keys)), tx))
for label, kinds in groups.items():
    req = 0.0
    parts = []
    for ph in ("prefill", "decode", "draft"):
        for kd in kinds:
            d = max(0.0, kb(b["s"], ph, kd) - kb(a["s"], ph, kd)) / 1e9
            if d:
                parts.append("%s/%s %.0f" % (ph[:4], kd, d))
            req += d
    print("  booked[%s] %.0f GB (%.1f GB/s) -> NVML/booked = %.3f | %s" % (
        label, req, req / span, rx / req if req else float("nan"), ", ".join(parts)))
