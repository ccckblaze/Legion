#!/usr/bin/env python3
"""Rebuild the fullwindow calibration cache from an arm's own log.

`exact()` prints every post it makes (`calib <n> units=<u> pad=<p> ptok=<t>`) and, when a chain lands,
its accepted count (`calib <i> ptok=<t> gen=<g>`). Joining the two by ptok, last match before the
summary, recovers (units, pad) - and the payload is a pure function of those two plus the prefix, so a
later arm can skip the search entirely (fullwindow.py verifies the cached bytes against its warm post).

usage: fw-harvest.py <f5/h15-n4> [--n 4] [--total 262144] [--gen 512] [--write]
"""
import json, os, re, sys

FILL = ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
        "the ledger grows one careful paragraph at a time. ")
ONE = " 1"
PATH = os.environ.get("FW_CALIB_CACHE", "/data/work/legion/f5/fw-calib.json")

args = sys.argv[1:]
src = args[0]
def flag(name, default=None):
    return args[args.index(name) + 1] if name in args else default
n = int(flag("--n", "4")); total = int(flag("--total", "262144")); gen = int(flag("--gen", "512"))
target = total - gen
salt = os.environ.get("AB_SALT", "")

detail = re.compile(r"^   calib \d+ units=(\d+) pad=(\d+) ptok=(\d+) err=")
summ = re.compile(r"^calib (\d+) ptok=(\d+) gen=(\d+)")

pend = []          # (units, pad, ptok) since the last summary
found = {}
for line in open(src, errors="replace"):
    line = line.rstrip("\n")
    m = detail.match(line)
    if m:
        pend.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
        continue
    m = summ.match(line)
    if m:
        i, pt = int(m.group(1)), int(m.group(2))
        hit = [p for p in pend if p[2] == pt]
        if hit:
            found[i] = hit[-1]
        pend = []

cal = {}
if os.path.exists(PATH):
    try:
        cal = json.load(open(PATH))
    except Exception:
        cal = {}
added = 0
for i, (units, pad, pt) in sorted(found.items()):
    prefix = "Stream %d of %d marker%s. " % (i, n, (" " + SALT) if (SALT := os.environ.get("AB_SALT", "")) else "")
    text = prefix + FILL * units + ONE * pad
    cal["%d|%s" % (target, prefix)] = {"ptok": pt, "text": text}
    added += 1
    print("chain %d units=%d pad=%d ptok=%d bytes=%d" % (i, units, pad, pt, len(text)))
print("HARVEST chains=%d/%d cache=%s" % (added, n, PATH))
if "--write" in args:
    tmp = PATH + ".tmp"
    os.makedirs(os.path.dirname(tmp), exist_ok=True)
    json.dump(cal, open(tmp, "w"))
    os.replace(tmp, PATH)
    print("HARVEST-WROTE %d entries" % len(cal))
