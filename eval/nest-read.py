#!/usr/bin/env python3
"""Read a nest-sample.sh capture: DRAM-side bytes and per-GPU NVLink flits, one row per second.

The MBA counters count 128-byte transfers on this chip (POWER9 nest, and `bwprobe` is what ties a
rate to it: run it while sampling and the printed GB/s divided by the counts x 128 is the scale).
Flits are reported raw until the same probe ties them, because NVLink2 flit size is a link width
question, not a documentation one.

Usage: nest-read.py FILE.nest [seconds]
"""
import re
import sys
import collections

MBA = re.compile(r"^\s*(\d+\.\d+)\s+(\d+)\s+nest_mba(\d)_imc/PM_MBA\d_(READ|WRITE)_BYTES/")
NTL = re.compile(r"^\s*(\d+\.\d+)\s+(\d+)\s+nest_nvlink(\d)_imc/PM_NTL(\d)_(TX|RX)_DATA_FLIT/")
MB_SCALE = 128  # bytes per MBA count; calibrate with bwprobe


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    mba = collections.defaultdict(dict)
    ntl = collections.defaultdict(dict)
    last = 0.0
    for line in open(sys.argv[1], errors="ignore"):
        m = MBA.match(line)
        if m:
            t, cnt, unit, kind = float(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)
            last = max(last, t)
            mba[round(t)][(unit, kind)] = cnt
            continue
        m = NTL.match(line)
        if m:
            t, cnt, gpu, lane, kind = float(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4), m.group(5)
            ntl[round(t)][(gpu, lane, kind)] = cnt
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    print("%9s %10s %10s   %s" % ("t", "dram GB/s", "wr GB/s", "tx flits per gpu (x1e6)"))
    for t in sorted(mba)[-n:]:
        d = mba[t]
        rd = sum(v for (u, k), v in d.items() if k == "READ")
        wr = sum(v for (u, k), v in d.items() if k == "WRITE")
        g = collections.defaultdict(int)
        for (gpu, lane, k), v in ntl.get(t, {}).items():
            if k == "TX":
                g[gpu] += v
        print("%9.1f %10.1f %10.1f   %s" % (t, rd * MB_SCALE / 1e9, wr * MB_SCALE / 1e9,
                                            " ".join("%d:%.0f" % (k, v / 1e6) for k, v in sorted(g.items()))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
