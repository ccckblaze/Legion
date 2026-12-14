import json, re, sys
# logbytes.py - a denominator taken from the engine's own per-step log lines instead of the
# /metrics gauges, so it is immune to gauge-refresh aliasing. `step timing` /
# `decode step timing` lines carry exact per-step bytes: model_gb (all reads) and the host-link
# part (pre_exp_host_gb / pre_kv_host_gb / exp_host_gb / kv_host_gb / dec_*_host_gb /
# dft_exp_host_gb). Compare the sum over the sampled span with the NVML nvlink_rx_bytes delta.
# Usage: logbytes.py <engine-log> <nvsamp.jsonl>
log, samp = sys.argv[1], sys.argv[2]
RE_TS = re.compile(r"^(\d{4}-\d\d-\d\d)T(\d\d):(\d\d):(\d\d)\.(\d+)Z")
HOST_KEYS = ("pre_exp_host_gb", "pre_kv_host_gb", "dec_exp_host_gb", "dec_kv_host_gb",
             "dft_exp_host_gb", "exp_host_gb", "kv_host_gb", "staged_gb")
def num(line, key):
    m = re.search(r"\b" + key + r"=([\d.eE+-]+)", line)
    return float(m.group(1)) if m else 0.0
steps = []
for line in open(log, errors="replace"):
    if "step timing" not in line:
        continue
    m = RE_TS.match(line)
    if not m:
        continue
    d, hh, mm, ss, frac = m.groups()
    tod = int(hh) * 3600 + int(mm) * 60 + int(ss) + float("0." + frac)
    host = sum(num(line, k) for k in HOST_KEYS)
    steps.append({"t": tod, "dur": num(line, "step_ms") / 1000.0, "gb": num(line, "model_gb"),
                  "host": host, "kind": "decode" if "decode step" in line else "prefill",
                  "day": d})
def gv(s, name):
    o = {}
    for k, v in s.items():
        if k.startswith("gpu|%s|" % name):
            o[k.rsplit('gpu="', 1)[1].rstrip('"')] = v
    return o
rows = [json.loads(l) for l in open(samp)]
buckets = []
tot_rx = 0.0
for a, b in zip(rows, rows[1:]):
    dt = b["t"] - a["t"]
    if dt <= 0.5:
        continue
    ra, rb = gv(a["s"], "nvlink_rx_bytes"), gv(b["s"], "nvlink_rx_bytes")
    if not rb:
        continue
    rx = sum(max(0.0, rb[k] - ra.get(k, 0)) for k in rb) / 1e9
    tot_rx += rx
    buckets.append({"t": b["t"] % 86400, "dt": dt, "rx": rx})
if not buckets or not steps:
    print("no data: buckets=%d steps=%d" % (len(buckets), len(steps))); sys.exit(1)
t0 = min(x["t"] for x in buckets); t1 = max(x["t"] for x in buckets)
# the log's seconds-of-day and the sampler's (local) seconds-of-day differ by the box's offset
shift = min(((s["t"] - t0) % 86400) for s in steps)
ins = [s for s in steps if t0 - 8 <= (s["t"] - shift) % 86400 <= t1 + 8]
gb = sum(s["gb"] for s in ins); host = sum(s["host"] for s in ins)
pf = sum(s["gb"] for s in ins if s["kind"] == "prefill")
pfh = sum(s["host"] for s in ins if s["kind"] == "prefill")
print("sampled span %.0f s (UTC s-of-day %.0f-%.0f, log shift %ds)" % (t1 - t0, t0, t1, shift))
print("step lines in span: %d (prefill %d / decode %d)" % (
    len(ins), sum(1 for s in ins if s["kind"] == "prefill"), sum(1 for s in ins if s["kind"] == "decode")))
print("log model_gb total %.0f GB (prefill %.0f / other %.0f)" % (gb, pf, gb - pf))
print("log host-link part %.0f GB (prefill %.0f)" % (host, pfh))
print("NVML nvlink_rx delta %.0f GB" % tot_rx)
if gb:
    print("NVML / log model_gb  = %.3f" % (tot_rx / gb))
if host:
    print("NVML / log host part = %.3f" % (tot_rx / host))
print("booked seconds in span: %.0f of %.0f s (%.0f%%)" % (
    sum(s["dur"] for s in ins), t1 - t0, 100.0 * sum(s["dur"] for s in ins) / (t1 - t0)))
