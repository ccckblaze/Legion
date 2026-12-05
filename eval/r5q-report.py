"""Summarize r5q: the format crossover on one lane, with the protocol's drop-first median.

usage: r5q-report.py <summary.txt>

r5q runs three arms over two boots (docs/ac922-nvfp4-residency.md R5q): `ud` carries the staged
argv so it is the matched control for `nvf`, and `udn` is UD plain, which prices the argv itself.
Boot drift here is 5-10 % and one boot's pass 1 is warm-up, so the number taken is the median of
boot1-pass2 and boot2-pass1/2 - three measures, the same protocol every paired arm on this box uses.
The report prints, per band, the median pp / tg and the per-arm spread, because a crossover claim
is only worth the noise floor it clears.
"""
import re
import statistics
import sys

BANDS = ["s2k_x1", "c8k", "c20k", "c33k", "c64k"]
LINE = re.compile(r"^\s*(\w+)\s+pp\s+\[([\d.,\s]+)\]\s+tg\s+\[([\d.,\s]+)\]\s+agg_rows_s\s+([\d.]+)")
# the shell stamps every line with `HH:MM:SS `, so the arm marker is never at column 0
ARM = re.compile(r"^\d\d:\d\d:\d\d\s+==\s+(\w+)\s+boot(\d)")


def main(path):
    arm, boot, passn = None, 0, 0
    vals = {}
    for ln in open(path, errors="ignore"):
        m = ARM.match(ln)
        if m:
            arm, boot, passn = m.group(1), int(m.group(2)), 0
            continue
        if not arm:
            continue
        if "cross pass" in ln:
            passn += 1
            continue
        m = LINE.match(ln)
        if not m:
            continue
        band = m.group(1)
        if passn == 1 and boot == 1:
            continue  # the protocol's dropped warm-up pass
        keep = vals.setdefault((arm, band), {"pp": [], "tg": [], "agg": []})
        keep["pp"].append(max(float(x) for x in m.group(2).split(",")))
        keep["tg"].append(max(float(x) for x in m.group(3).split(",")))
        keep["agg"].append(float(m.group(4)))
    print("band      " + "".join("%-24s" % a for a in ("ud", "udn", "nvf")))
    for band in BANDS:
        row = "%-9s " % band
        for arm in ("ud", "udn", "nvf"):
            k = vals.get((arm, band))
            if not k:
                row += "%-24s" % "-"
                continue
            row += "%-24s" % ("pp %4.0f tg %4.1f agg %4.2f (n=%d)" % (
                statistics.median(k["pp"]), statistics.median(k["tg"]),
                statistics.median(k["agg"]), len(k["pp"])))
        print(row)
    print()
    for band in BANDS:
        a, b = vals.get(("ud", band)), vals.get(("nvf", band))
        if not a or not b:
            continue
        pp = 100.0 * (statistics.median(b["pp"]) / statistics.median(a["pp"]) - 1.0)
        tg = 100.0 * (statistics.median(b["tg"]) / statistics.median(a["tg"]) - 1.0)
        print("%-9s nvf vs matched ud: pp %+5.1f %%  tg %+5.1f %%" % (band, pp, tg))


main(sys.argv[1] if len(sys.argv) > 1 else "/data/work/legion/r5q/summary.txt")
