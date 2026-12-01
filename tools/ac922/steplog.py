"""Summarize LEGION_DEBUG_STEP_TIMING lines: the per-step bill, grouped by prompt groups.

Usage: python3 steplog.py <LOG> [SINCE_UTC_ISO]
"""
import re
import sys

path = sys.argv[1]
since = sys.argv[2] if len(sys.argv) > 2 else ""

buckets = {}
for ln in open(path, errors="replace"):
    if "step timing" not in ln:
        continue
    if since and ln[:19] < since:
        continue
    d = dict(re.findall(r"(\w+)=([^\s]+)", ln))
    toks = sum(int(x) for x in re.findall(r"\d+", d["chunk_tokens"]))
    if not toks:
        continue
    gib = sum(int(x) for x in re.findall(r"\d+", d["stage_mib"])) / 1024.0
    g = int(d["groups"])
    b = buckets.setdefault(g, [0, 0.0, 0.0, 0.0])
    b[0] += 1
    b[1] += toks
    b[2] += float(d["step_ms"]) / 1e3
    b[3] += gib

print("%6s %7s %12s %10s %14s %12s %11s" % (
    "groups", "steps", "tokens", "wall_s", "GiB/stage-sum", "MiB/token", "ms/token"))
for g in sorted(buckets):
    n, tk, s, gib = buckets[g]
    print("%6d %7d %12.1f %10.1f %14.1f %12.2f %11.3f" % (
        g, n, tk, s, gib, gib * 1024.0 / tk if tk else 0, s * 1e3 / tk if tk else 0))
