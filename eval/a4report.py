#!/usr/bin/env python3.11
"""a4report.py <f5/async4 dir> - the two-factor cold-prefill table, rebuilt from the archives.

async4.sh prints the same table at the end of its run, but it reads `$OUT/<tag>.seg.log`, and that
file is sliced with a line offset taken from a variable the boot() helper never manages to set
(`local lg=$(ls …) pos=$(wc -l < "$lg")` expands both words before either name exists, so nounset
kills the second one).  Rather than edit a script that is mid-run, this reconstructs the same
input: the log file for every arm is recorded in bill.txt, and each measured boot writes its own
file, so the whole file IS the arm's segment - no offset needed.

Facts it prints, in the order a reader needs them:
  1. per-request cold rows (the fixture's own wall is the ruler, so they are listed, not averaged);
  2. per arm the median of the two engine counters whose quotient is the rate - weight bytes
     streamed per token (the capacity/scheduling term) and the achieved GB/s (the bandwidth term) -
     because a flag that moves one of them can look like it moved the other;
  3. the same medians grouped by arm name with the offset digits stripped, so a third arm cannot
     be folded into "base" by a substring match.

Usage: python3.11 eval/a4report.py f5/async4 [--logs DIR ...]
"""
import json
import os
import re
import statistics
import sys

DEEP_MIN = 32768        # the deep band: below this, a cold pass is not our shape
COLD_MAX_CACHED = 1024  # above this the prompt was not cold, it was a revive


def cold_rows(path):
    """(tok/s, MB of weights per token, achieved GB/s) for every cold deep request in a log."""
    out = []
    with open(path, errors="replace") as f:
        for ln in f:
            if "request done" not in ln:
                continue
            d = dict(re.findall(r"(\w+)=([0-9.]+)", ln))
            try:
                pt = float(d.get("prompt_tokens", 0))
                ca = float(d.get("cached_tokens", 0))
                pf = float(d.get("prefill_seconds", 0))
                gb = float(d.get("prefill_model_gb", 0))
                gbs = float(d.get("prefill_model_gb_s", 0))
            except ValueError:
                continue
            if pt >= DEEP_MIN and ca <= COLD_MAX_CACHED and pf > 0 and gbs > 0:
                out.append((pt / pf, gb / pt * 1e3, gbs, pt, pf))
    return out


def seglogs(outdir, logdirs):
    """One log per arm: the sliced one if it exists and has cold rows, else the boot's own file."""
    arms, want = [], {}
    bill = os.path.join(outdir, "bill.txt")
    if os.path.exists(bill):
        for ln in open(bill, errors="replace"):
            m = re.search(r"A4 (\S+) up log=(\S+)", ln)
            if m:
                want.setdefault(m.group(1), os.path.basename(m.group(2)))
    for tag, fname in sorted(want.items()):
        sliced = os.path.join(outdir, "%s.seg.log" % tag)
        choice = None
        if os.path.exists(sliced) and cold_rows(sliced):
            choice = sliced
        for d in logdirs:
            p = os.path.join(d, fname)
            if choice is None and os.path.exists(p) and cold_rows(p):
                choice = p
        arms.append((tag, choice))
    return arms


def med(rows, i):
    return statistics.median([r[i] for r in rows])


def main():
    outdir = sys.argv[1]
    rest = sys.argv[2:]
    extra = [rest[i + 1] for i, a in enumerate(rest) if a == "--logs"]
    logdirs = ["/data/work/legion/logs-a4", "/data/work/legion/logs"] + extra
    agg = os.path.join(outdir, "agg.jsonl")
    if os.path.exists(agg):
        print("== fixture rows (cold prefill wall is the ruler; revive = the pass was not cold)")
        for ln in open(agg):
            if not ln.strip():
                continue
            r = json.loads(ln)
            print("  %-22s %s wall=%.1fs toks=%d ptok=%s ttft=%s"
                  % (r.get("label"), r.get("arm"), r.get("wall", 0), r.get("toks", 0),
                     r.get("ptok"), r.get("ttft")))
    print("== cold deep requests per boot (prompt_tokens>=%d, cached<=%d)" % (DEEP_MIN, COLD_MAX_CACHED))
    print("   %-14s %3s %9s %11s %10s   %s" % ("arm", "n", "tok/s", "MB/token", "GB/s", "per request"))
    groups = {}
    for tag, path in seglogs(outdir, logdirs):
        if not path:
            print("   %-14s   -  (no cold deep request in this boot yet)" % tag)
            continue
        rows = cold_rows(path)
        groups.setdefault(re.sub(r"\d+$", "", tag), []).extend(rows)
        print("   %-14s %3d %9.0f %11.2f %10.1f   %s   [%s]" % (
            tag, len(rows), med(rows, 0), med(rows, 1), med(rows, 2),
            " ".join("%.0f" % r[0] for r in rows), os.path.basename(path)))
    arms = list(groups)
    if len(arms) >= 2:
        b = [med(groups[arms[0]], i) for i in range(3)]
        print("== vs %s (median cold prefill rate; the two factors are what the flag moved)" % arms[0])
        for a in arms[1:]:
            m = [med(groups[a], i) for i in range(3)]
            print("   %-10s tok/s %6.0f -> %6.0f (%+.1f %%) | MB/token %6.2f -> %6.2f (%+.1f %%) |"
                  " GB/s %5.1f -> %5.1f (%+.1f %%)"
                  % (a, b[0], m[0], 100 * (m[0] - b[0]) / b[0], b[1], m[1],
                     100 * (m[1] - b[1]) / b[1], b[2], m[2], 100 * (m[2] - b[2]) / b[2]))
    else:
        print("   (need >=2 arms present: %s)" % arms)
    detf = os.path.join(outdir, "det.txt")
    if os.path.exists(detf):
        print("== determinism gate")
        for ln in open(detf, errors="replace"):
            if "det_same" in ln:
                print("  " + ln.strip()[:150])


if __name__ == "__main__":
    main()
