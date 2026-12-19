#!/usr/bin/env python3.11
"""Two-factor table for the alternating-order boots, from an explicit file -> arm map.

`eval/async4.sh`'s own summary groups by stripping trailing digits from the seg-log name, which
silent-collapses when two arms share a tag (the det loop clobbered the outer counter).  Here the
map is stated on the command line, so an overwritten tag cannot invent a third arm.

Reads, per cold deep request (prompt_tokens >= 32768, cached <= 1024):
  tok/s     = prompt_tokens / prefill_seconds          -- the quotient
  MB/token  = prefill_model_gb / prompt_tokens * 1e3   -- bytes each token must stream (capacity term)
  GB/s      = prefill_model_gb_s                       -- achieved streaming rate (bandwidth term)
Usage: async4tab.py <dir> arm=file[,file...] ...
"""
import glob
import os
import re
import statistics
import sys


def rows(path):
    out = []
    with open(path, errors="replace") as f:
        for ln in f:
            if "request done" not in ln:
                continue
            d = dict(re.findall(r"(\w+)=([0-9.]+)", ln))
            pt = float(d.get("prompt_tokens", 0))
            ca = float(d.get("cached_tokens", 0))
            pf = float(d.get("prefill_seconds", 0))
            gb = float(d.get("prefill_model_gb", 0))
            gbs = float(d.get("prefill_model_gb_s", 0))
            if pt >= 32768 and ca <= 1024 and pf > 0 and gbs > 0:
                out.append((pt / pf, gb / pt * 1e3, gbs, pf))
    return out


def main():
    base = sys.argv[1]
    arms = []
    for spec in sys.argv[2:]:
        name, _, files = spec.partition("=")
        paths = []
        for pat in files.split(","):
            paths += glob.glob(pat if os.path.isabs(pat) else os.path.join(base, pat))
        arms.append((name, sorted(paths)))
    print("  %-10s %-18s %3s %8s %9s %6s %8s" % ("arm", "source", "n", "tok/s", "MB/token", "GB/s", "pf_s"))
    data = {}
    for name, paths in arms:
        rs = [r for p in paths for r in rows(p)]
        if not rs:
            print("  %-10s %-18s  (no cold deep rows)" % (name, ",".join(os.path.basename(p) for p in paths)))
            continue
        med = [statistics.median(c) for c in zip(*rs)]
        print("  %-10s %-18s %3d %8.0f %9.2f %6.1f %8.1f" % (
            name, ",".join(os.path.basename(p) for p in paths), len(rs), med[0], med[1], med[2], med[3]))
        data[name] = med
    names = list(data)
    if len(names) >= 2:
        b = data[names[0]]
        for a in names[1:]:
            m = data[a]
            print("  vs %s: tok/s %+.1f%% | MB/token %+.1f%% | GB/s %+.1f%%" % (
                names[0], 100 * (m[0] - b[0]) / b[0], 100 * (m[1] - b[1]) / b[1], 100 * (m[2] - b[2]) / b[2]))


main()
