#!/usr/bin/env python3.11
"""s92sum.py - the parity table from the files s92parity already wrote (docs 59.23).

  f6/s92-b<boot>-<arm>-r<rep>.jsonl   ladder records (agg_tg, per_stream, ttft, wall) - medians
                                      across boots/reps per band, and the nvf4/ud ratio.
  f6/s92-b<boot>-<arm>-r<rep>.log    "warm wall ... pp ..." lines.
  f6/s92.log                          the arm order, boot marks, fused step hits.
Reads only. Run after the chain, or while a later boot is still running to see finished arms.
"""
import glob, json, os, re, statistics

F6 = os.environ.get("S92_F6", "/data/work/legion/f6")
rows = {}
for path in sorted(glob.glob(F6 + "/s92-b*-*-r*.jsonl")):
    m = re.search(r"s92-b(\d+)-(\w+?)-r(\d+)\.jsonl", path)
    if not m:
        continue
    boot, arm = m.groups()[:2]
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        rows.setdefault((arm, d["arm"] if str(d["arm"]).startswith("C") else "C%s" % d["arm"]), []).append(d)
print("=== UD-vs-NVFP4 parity ladder (6-card promoted shape, alternating boots) ===")
print("%-4s %8s %8s %7s %6s   %s" % ("band", "nvf4", "ud", "ratio", "GB/tok", "n (boots x reps)"))
bands = sorted({b for (_, b) in rows if b.startswith("C")}, key=lambda x: int(x[1:]))
for band in bands:
    n = rows.get(("nvf4", band), [])
    u = rows.get(("ud", band), [])
    if not n and not u:
        continue
    an = statistics.median(r["agg_tg"] for r in n) if n else float("nan")
    au = statistics.median(r["agg_tg"] for r in u) if u else float("nan")
    gb = statistics.median(r.get("bytes_per_token_gb", 0) for r in n) if n else 0
    ratio = an / au if n and u else float("nan")
    print("%-4s %8.2f %8.2f %7.3f %6.2f   %d/%d" % (band, an, au, ratio, gb, len(n), len(u)))
for tag, pat in (("warm wall", "warm wall"),):
    for path in sorted(glob.glob(F6 + "/s92-b*.log")):
        for line in open(path, errors="replace"):
            if pat in line:
                print("%-22s %s" % (os.path.basename(path)[:-4], line.strip()))
                break
for line in open(F6 + "/s92.log", errors="replace"):
    if "fused-small-step-hits" in line or "boot" in line and "up" in line:
        print(line.strip())
