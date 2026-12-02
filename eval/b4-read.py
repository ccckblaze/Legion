#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read the /metrics sidecar for one arm's window and answer batch 4's question: d.

The engine exports NVML's hardware counters as CUMULATIVE series (bytes since boot, busy seconds
integrated over samples), so a rate is always a difference of two samples. This tool takes the
sidecar file plus a [t0, t1] window (unix seconds, CST or UTC does not matter as long as both ends
come from the same source) and prints, per GPU:

  sm%   = d(legion_gpu_sm_busy_seconds)   / d(legion_gpu_sampled_seconds)
  mem%  = d(legion_gpu_memory_busy_seconds)/ d(legion_gpu_sampled_seconds)
  nvlink_rx/tx, pcie_rx/tx in GB/s

Why these are the number the anatomy is missing: tg = rows x BW / bytes_per_round, and BW is only a
ceiling if the round is busy reaching it. sm% near 100 => the round is device-limited and only
fewer bytes per round (micro, residency) can move the aggregate; sm% near 30 => the round is waiting
and overlap/scheduling is the lever. V100 has no GPM, so NVML's utilization integrals are the only
hardware view available here (see src/hw/counters.rs).

Python 3.6 (the box has no f-strings).
"""
import re
import sys

SERIES = {
    "sm_busy_s": "legion_gpu_sm_busy_seconds",
    "mem_busy_s": "legion_gpu_memory_busy_seconds",
    "sampled_s": "legion_gpu_sampled_seconds",
    "nvlink_rx": "legion_gpu_nvlink_rx_bytes",
    "nvlink_tx": "legion_gpu_nvlink_tx_bytes",
    "pcie_rx": "legion_gpu_pcie_rx_bytes",
    "pcie_tx": "legion_gpu_pcie_tx_bytes",
}

LINE = re.compile(r"^([a-z_0-9]+)\{([^}]*)\}\s+([0-9eE+\-.nanNaN]+)\s*$")


def samples(path, t0=None, t1=None):
    """Yield (ts, {name: {(label_dict): value}}) for the samples inside the window."""
    ts = None
    cur = None
    with open(path, "r", errors="ignore") as fh:
        for raw in fh:
            line = raw.rstrip("\n")
            if line.startswith("@ "):
                try:
                    ts = float(line.split()[1])
                except ValueError:
                    continue
                if cur is not None:
                    yield cur
                cur = None
                if t0 is not None and ts < t0:
                    cur = None
                    ts_marker = True
                else:
                    cur = (ts, {})
                continue
            if cur is None or not line or line.startswith("#"):
                continue
            m = LINE.match(line)
            if not m:
                continue
            if t1 is not None and cur[0] > t1:
                continue
            name, labels, val = m.group(1), m.group(2), m.group(3)
            try:
                v = float(val)
            except ValueError:
                continue
            gpu = ""
            for part in labels.split(","):
                if part.startswith("gpu="):
                    gpu = part.split("=", 1)[1].strip('"')
            cur[1].setdefault(name, {})[gpu] = v
    if cur is not None:
        yield cur


def main():
    if len(sys.argv) < 2:
        sys.stderr.write("usage: b4-read.py FILE [t0] [t1]\n")
        return 1
    path = sys.argv[1]
    t0 = float(sys.argv[2]) if len(sys.argv) > 2 else None
    t1 = float(sys.argv[3]) if len(sys.argv) > 3 else None

    prev = None
    rows = []
    for ts, data in samples(path, t0, t1):
        if prev is not None:
            dt = ts - prev[0]
            if dt > 0.5:
                rows.append((ts, dt, data, prev[1]))
        prev = (ts, data)
    if not rows:
        print("no sample pairs in the window (engine answered %d times)" % 0)
        return 0

    # A series with no gpu label would otherwise print as an empty row.
    gpus = sorted({g for _, _, d, _ in rows for n in d.values() for g in n if g})
    print("pairs=%d window_span=%.0fs gpus=%s" % (len(rows), rows[-1][0] - rows[0][0], ",".join(gpus)))
    print("gpu  sm%   mem%  nvlink_rx  nvlink_tx  pcie_rx  pcie_tx   (GB/s over the window)")
    for g in gpus:
        acc = {}
        for ts, dt, cur, old in rows:
            for key, name in sorted(SERIES.items()):
                if name in cur and name in old and g in cur[name] and g in old[name]:
                    d = cur[name][g] - old[name][g]
                    acc.setdefault(key, []).append((d, dt))

        def rate(key):
            if key not in acc:
                return None
            num = sum(x[0] for x in acc[key])
            den = sum(x[1] for x in acc[key])
            return num / den if den else None

        def fmt(v, scale=1.0):
            return "  --  " if v is None else ("%6.2f" % (v / scale))

        sampled = rate("sampled_s")
        sm = rate("sm_busy_s")
        mem = rate("mem_busy_s")
        pct = lambda x: " -- " if x is None or sampled is None or sampled == 0 else "%4.0f" % (100.0 * x / sampled)
        gb = lambda x: fmt(x, 1e9)
        print("  %s  %s  %s  %s  %s  %s  %s  %s" % (
            g.rjust(3), pct(sm), pct(mem),
            gb(rate("nvlink_rx")), gb(rate("nvlink_tx")),
            gb(rate("pcie_rx")), gb(rate("pcie_tx")),
            "sampled=%4.0f%%" % (100.0 * sampled) if sampled is not None else "sampled= -- "))
    if not gpus:
        print("(no legion_gpu_* series present: this arm was booted without --hw-counters)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
