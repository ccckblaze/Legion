#!/usr/bin/env python3
"""Price a decode-only round against a prompt-bearing one, from an arm's log (AC922 #459.36).

`LEGION_DECODE_INTERLEAVE` makes the engine run steps with no prompt chunk between the prompt
steps, and the step timings of the two kinds are the whole question: a cheap round at 40 ms buys
an advance for every row for a tenth of what a prompt round costs, one at 400 ms buys nothing and
only spends the wall clock. Prints the two medians, per row count, and what the interleave cost
the arm in prefill.

Usage: cheap-rounds.py LOG [LOG...]
"""
import collections
import re
import statistics
import sys

DEC = re.compile(
    r"decode step timing (?:step=\d+ )?rows=(\d+) verify=(\w+) step_ms=([\d.]+) decode_model_gb=([\d.]+)"
)
PROMPT = re.compile(r"step timing step=\d+ groups=\d+ chunk_tokens=\[([^\]]*)\] decode_rows=(\d+) verify=(\w+) step_ms=([\d.]+) model_gb=([\d.]+)")


def main(paths):
    dec = collections.defaultdict(list)
    pmt = collections.defaultdict(list)
    for path in paths:
        try:
            fh = open(path, errors="ignore")
        except OSError as e:
            print("%s: %s" % (path, e))
            continue
        with fh:
            for line in fh:
                m = DEC.search(line)
                if m:
                    if m.group(2) == "false":
                        dec[int(m.group(1))].append((float(m.group(3)), float(m.group(4))))
                    continue
                m = PROMPT.search(line)
                if m:
                    ch = sum(int(x) for x in m.group(1).split(",") if x.strip())
                    rounds = max(round(ch / 512.0), 1)
                    pmt[min(int(m.group(2)), 8)].append((float(m.group(4)) / rounds,
                                                         float(m.group(5)) / rounds))
    print("%4s %8s %9s %9s   %8s %9s %9s" %
          ("rows", "n_dec", "dec_ms", "dec_GB", "n_pmt", "pmt_ms/r", "pmt_GB/r"))
    for rows in sorted(set(list(dec) + list(pmt))):
        d = dec.get(rows, [])
        p = pmt.get(rows, [])
        print("%4d %8d %9s %9s   %8d %9s %9s" % (
            rows, len(d),
            "%.1f" % statistics.median([x[0] for x in d]) if d else "-",
            "%.2f" % statistics.median([x[1] for x in d]) if d else "-",
            len(p),
            "%.0f" % statistics.median([x[0] for x in p]) if p else "-",
            "%.1f" % statistics.median([x[1] for x in p]) if p else "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["-"]))
