#!/usr/bin/env python3.11
"""Host expert slabs per decode step, by how many rows shared the window.

The ticket's mechanism is a byte count, not a rate: `decode step timing` prints `exp_host_gb` for
one step, and a nonzero value is a whole number of expert slabs (the same bytes the VRAM copy
serves as `exp_dev_gb`).  So read the mechanism directly:

  slabs/step = exp_host_gb / slab          (how many experts the step had to read over C2C)
  step_ms                                  (what the window cost)
  rows                                     (how many streams were in it)

A polluted cache shows up as slabs/step rising with the number of rows in flight, and as a band of
expensive steps right after a cold deep prefill.  Usage: tallycurve.py <seg.log> [seg.log...]
"""
import re
import statistics
import sys
from collections import defaultdict

FIELDS = re.compile(r"(\w+)=(-?[0-9.]+)")
SLAB = 0.0052224  # GB, the smallest nonzero exp_host quantum (one expert slab)


def main():
    for path in sys.argv[1:]:
        per = defaultdict(list)      # rows -> [(exp_host_gb, step_ms, exp_dev_gb)]
        pre = []                     # prompt-bearing steps: (decode_rows, pre_exp_host_gb, step_ms)
        with open(path, errors="replace") as f:
            for ln in f:
                if "decode step timing" in ln:
                    d = dict(FIELDS.findall(ln))
                    per[int(d.get("rows", 0))].append(
                        (float(d.get("exp_host_gb", 0)), float(d.get("step_ms", 0)),
                         float(d.get("exp_dev_gb", 0))))
                elif "step timing" in ln and "chunk_tokens" in ln:
                    d = dict(FIELDS.findall(ln))
                    pre.append((int(d.get("decode_rows", 0)),
                                float(d.get("pre_exp_host_gb", 0)),
                                float(d.get("step_ms", 0))))
        print("== %s" % path)
        print("   %-6s %5s %10s %9s %9s %9s" % ("rows", "n", "slabs/step", "host MB/st", "dev MB/st", "ms/step"))
        for rows in sorted(per):
            v = per[rows]
            if not v:
                continue
            slabs = statistics.mean(a[0] for a in v) / SLAB
            host = statistics.mean(a[0] for a in v) * 1e3
            dev = statistics.mean(a[1 - 1] for a in v)  # placeholder, replaced below
            dev = statistics.mean(a[2] for a in v) * 1e3
            ms = statistics.median(a[1] for a in v)
            print("   %-6d %5d %10.2f %9.1f %9.1f %9.1f" % (rows, len(v), slabs, host, dev, ms))
        if pre:
            host = statistics.mean(p[1] for p in pre)
            print("   prompt-bearing steps: n=%d mean pre_exp_host=%.0f MB, mean step_ms=%.0f, "
                  "decode rows alongside=%.2f" % (len(pre), host * 1e3,
                                                  statistics.mean(p[2] for p in pre),
                                                  statistics.mean(p[0] for p in pre)))
        if not per and not pre:
            print("   (no step timing lines - was LEGION_DEBUG_STEP_TIMING on for this boot?)")


main()
