#!/usr/bin/env python3.11
"""s89sum.py - the night's two tables, from the files the chains already wrote.

  f6/s88-<arm>-r<rep>.jsonl   the aggregate ladder (aggarm8 records per band: agg_tg, per_stream,
                              ttft, bytes/token) - medians over reps, because C4 moves +-8% inside
                              one boot and a single sample proves nothing.
  f6/looppm-<arm>-f<frac>.txt the first-token margin per arm (plain ctok + EOS_MARGIN).

Nothing here re-measures anything; it only reads. Run it after the chain, or while an arm is still
booting to see the arms that finished.
"""
import glob, json, os, re, statistics, sys

F6 = os.environ.get("S89_F6", "/data/work/legion/f6")


def ladder():
    rows = {}
    DIGES = {}
    for path in sorted(glob.glob(F6 + "/s88-*-r*.jsonl")):
        arm = re.search(r"s88-(\w+?)-r", path).group(1)
        for line in open(path):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            rows.setdefault((arm, d["arm"]), []).append(d)
    if not rows:
        print("ladder: no samples yet")
        return
    print("=== aggregate ladder (full window %d, seed 20261208) ===" % 262144)
    print("%-4s %-4s %8s %8s %7s  %s" % ("arm", "band", "agg", "wall", "GB/tok", "per-stream / ttft"))
    for (arm, band) in sorted(rows, key=lambda x: (x[0], int(x[1][1:]))):
        rs = rows[(arm, band)]
        agg = statistics.median(r["agg_tg"] for r in rs)
        wall = statistics.median(r["wall"] for r in rs)
        gb = statistics.median(r.get("bytes_per_token_gb", 0) for r in rs)
        ps = rs[-1]["per_stream"]
        tt = rs[-1]["ttft"]
        # answer digests: same geometry across reps = cold-vs-revive equivalence;
        # A vs B at one band = 4-vs-6 split invariance (printed below the table).
        dg = {i: sorted({str(r["ares"][i]) for r in rs if r.get("ares") and i < len(r["ares"])})
              for i in range(8)}
        DIGES[(arm, band)] = dg
        print("%-4s %-4s %8.2f %8.0f %7.2f  %s | %s  (n=%d)"
              % (arm, band, agg, wall, gb,
                 " ".join("-" if x is None else "%.1f" % x for x in ps),
                 " ".join("-" if x is None else "%.1f" % x for x in tt), len(rs)))
    if DIGES:
        print("--- answer digests (one line per stream; equal across reps = revive is exact) ---")
        for (arm, band) in sorted(DIGES, key=lambda x: (x[0], int(x[1][1:]))):
            vals = [",".join(v) if v else "-" for v in DIGES[(arm, band)].values()]
            if any(vals):
                print("%-4s %-4s %s" % (arm, band, " ".join(vals)))
        for band in sorted({b for (_, b) in DIGES}, key=lambda x: int(x[1:])):
            if ("A", band) in DIGES and ("B", band) in DIGES:
                same = all(set(DIGES[("A", band)].get(i, [])) == set(DIGES[("B", band)].get(i, []))
                           for i in DIGES[("A", band)] if DIGES[("A", band)][i] and DIGES[("B", band)].get(i))
                print("A-vs-B %s: %s" % (band, "IDENTICAL" if same else "differs (shape/budget changed the greedy path)" if any(DIGES[("B", band)].values()) else "no B digests"))


def margins():
    print("\n=== first-token margin at prompt-end ===")
    print("%-18s %6s %8s %10s %10s  %s" % ("arm", "ctok", "finish", "first", "EOS", "margin(nats)"))
    for path in sorted(glob.glob(F6 + "/looppm-*.txt")):
        tag = os.path.basename(path)[len("looppm-"):-len(".txt")]
        txt = open(path, errors="replace").read()
        pl = re.search(r"plain: ctok=(\S+) finish=(\S+)", txt)
        fm = re.search(r"first=(\S+)\s+lp=([-\d.]+)", txt)
        eos = re.search(r"EOS_MARGIN=([-\d.]+) \(first=([-\d.]+) eos=([-\d.]+)", txt)
        if not pl:
            print("%-18s  (no plain line: %s)" % (tag, txt.strip().splitlines()[-1][:60] if txt.strip() else "empty"))
            continue
        first = fm.group(2) if fm else "-"
        if eos:
            print("%-18s %6s %8s %10s %10s  %s"
                  % (tag, pl.group(1), pl.group(2), first, eos.group(3), eos.group(1)))
        elif "EOS-NOT-IN-TOP" in txt:
            print("%-18s %6s %8s %10s %10s  %s"
                  % (tag, pl.group(1), pl.group(2), first, "masked", "row is masked, not raw"))
        else:
            print("%-18s %6s %8s %10s %10s  %s" % (tag, pl.group(1), pl.group(2), first, "-", "no rows"))


if __name__ == "__main__":
    ladder()
    margins()
