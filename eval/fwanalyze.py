"""Turn fullwindow.py JSON into honest concurrency numbers.

`sum_tg` (the sum of per-stream tok/s) is only an aggregate when the streams actually decode at the
same time. If admission serialises them, summing their private rates reports a concurrency the
machine never had - which is exactly how a "budget 524288 beats 1048576 by 35%" reading was produced
and then destroyed. So compute three separate things and never conflate them:

  overlap_s  : seconds during which all n streams were decoding at once
  wall_tput  : n*gen / span  (end-to-end tokens delivered per wall second; always honest)
  inst_agg   : sum of per-stream rates, valid ONLY if overlap_s > 0

usage: fwanalyze.py <deep-arms.out> [more...]
"""
import json
import re
import sys

BOOT = re.compile(r"=== BOOT (\w+) : (.*) ===")


def analyse(path):
    boot = "?"
    args = ""
    for line in open(path, errors="replace"):
        m = BOOT.search(line)
        if m:
            boot, args = m.group(1), m.group(2)
            continue
        s = line.strip()
        if not s.startswith("{"):
            continue
        try:
            d = json.loads(s)
        except Exception:
            continue
        n, gen = d.get("n"), d.get("gen")
        tg, ttft, span = d.get("tg") or [], d.get("ttft") or [], d.get("span") or 0
        if not tg or len(tg) != len(ttft):
            continue
        iv = [(t, t + (gen or 0) / g) for t, g in zip(ttft, tg) if g]
        lo = max(a for a, _ in iv)
        hi = min(b for _, b in iv)
        overlap = hi - lo
        wall = n * (gen or 0) / span if span else 0
        print("%-4s n=%d %-52s" % (boot, n, args[:52]))
        print("     overlap %6.1fs | wall_tput %5.1f tok/s | inst_agg %5.1f%s | per-stream %s" % (
            overlap, wall, sum(tg), "  (SUM_TG IS FAKE: streams never co-decoded)"
            if overlap <= 0 else "", [round(x, 1) for x in tg]))
        print("     ttft %s | span %.1fs | held %s/%s exact %s" % (
            [round(x, 1) for x in ttft], span, d.get("held_edge"), n, d.get("all_prompt_exact")))


for p in sys.argv[1:]:
    print("#### %s" % p)
    analyse(p)
