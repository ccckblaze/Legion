#!/usr/bin/env python3
"""Turn POWER9 nest MBA counters into GB/s, calibrated instead of guessed.

The MBA units are transfers whose size is not documented consistently (128 B is the usual claim,
and with it the storm reads 310 GB/s, which is above any DRAM roof this box shows). So calibrate:
run bwprobe (which prints an achieved GB/s) under `perf stat -a -I 1000` over the same counters,
then

    nest-calib.py scale  calib.nest  104.3      # bytes per count, and its residuals
    nest-calib.py series arm.nest               # per-second aggregate + per-MBA GB/s
    nest-calib.py summary arm.nest [arm.nest..] # median/p90 per file, for the arm table

MBAs 0-3 are one socket and 4-7 the other (the pattern in every sample so far is symmetric in
pairs: 0~1~4~5, 3~6, 2~7, which is what channels per socket look like). `series` therefore also
prints socket sums, which is the question the roof-vs-delivery note asks: does one socket carry
the expert reads while the other idles?

Python 3.6 (the box's only python): no f-strings with =, no walrus.
"""
import re
import statistics
import sys

MBA_RE = re.compile(r"\s+(\d+\.\d+)\s+(\d+)\s+nest_mba(\d)_imc/PM_MBA\d_(READ|WRITE)_BYTES/")


def load(path):
    """seconds -> {(mba, kind): counts}, plus the file's time span."""
    rows = {}
    for line in open(path, errors="ignore"):
        m = MBA_RE.search(line)
        if not m:
            continue
        t = round(float(m.group(1)))
        rows.setdefault(t, {})[(int(m.group(3)), m.group(4))] = int(m.group(2))
    return rows


def rates(rows, kind="READ"):
    out = []
    for t in sorted(rows):
        d = rows[t]
        per = [d.get((i, kind), 0) for i in range(8)]
        if sum(per) == 0:
            continue
        out.append((t, per))
    return out


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    cmd = sys.argv[1]
    if cmd == "scale":
        rows = load(sys.argv[2])
        known = float(sys.argv[3])          # GB/s printed by bwprobe
        rr = rates(rows)
        if not rr:
            print("no MBA rows in %s" % sys.argv[2])
            return 1
        tot = statistics.median([sum(p) for _, p in rr])
        scale = known * 1e9 / tot
        print("file %s  known %.1f GB/s  median counts/s %.3e  -> %.2f B/unit"
              % (sys.argv[2], known, tot, scale))
        sockets = statistics.median([sum(p[:4]) for _, p in rr]), statistics.median([sum(p[4:]) for _, p in rr])
        print("  socket split of counts: 0-3 %.3e (%.0f%%)  4-7 %.3e (%.0f%%)"
              % (sockets[0], 100.0 * sockets[0] / max(1, sum(sockets)),
                 sockets[1], 100.0 * sockets[1] / max(1, sum(sockets))))
        return 0
    if cmd in ("series", "summary"):
        scale = float([a for a in sys.argv[2:] if a.startswith("scale=")] and
                      [a for a in sys.argv[2:] if a.startswith("scale=")][0][6:] or 0)
        files = [a for a in sys.argv[2:] if not a.startswith("scale=")]
        if scale <= 0:
            print("pass scale=<B per count> (from `scale` above)")
            return 1
        for f in files:
            rr = rates(load(f))
            if not rr:
                print("%-40s no data" % f)
                continue
            agg = [sum(p) * scale / 1e9 for _, p in rr]
            s0 = [sum(p[:4]) * scale / 1e9 for _, p in rr]
            s8 = [sum(p[4:]) * scale / 1e9 for _, p in rr]
            def pc(v, q):
                v = sorted(v)
                return v[min(len(v) - 1, int(len(v) * q))]
            print("%-44s n=%4d  agg p50 %6.1f p90 %6.1f  socket0 %5.1f  socket8 %5.1f GB/s"
                  % (f, len(agg), pc(agg, .5), pc(agg, .9), pc(s0, .5), pc(s8, .5)))
            if cmd == "series":
                for (t, p), a, x, y in zip(rr, agg, s0, s8):
                    if int(t) % 10 == 0:
                        print("   t=%5ds agg %6.1f  s0 %6.1f  s8 %6.1f   per-mba %s"
                              % (t, a, x, y, [int(v * scale / 1e9) for v in p]))
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main())
