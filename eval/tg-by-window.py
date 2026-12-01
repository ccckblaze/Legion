#!/usr/bin/env python3
"""Per-request window depth vs measured rate: the log-side twin of the panel tiles.

The panel reports one median over the last 5 minutes.  That is the right headline but the
wrong diagnostic: on this box a shallow request runs ~45 tok/s and a deep one ~3, and a
single median of 33.6 hides both populations.  This script buckets the engine's own
`request done` lines by prompt depth and prints n with every rate, which is the standing
rule here (no rate without its sample count), plus the queue and revive view of the same
requests.

Read-only.  Usage:  python3 eval/tg-by-window.py [logfile|-]  (default: newest legion-4 log)
"""
import glob
import os
import re
import sys

DEPTH = (0, 4096, 16384, 65536, 131072, 200000, 10 ** 9)
LABEL = ("<=4K", "4-16K", "16-64K", "64-131K", "131-200K", ">200K")
KV = re.compile(r"(\w+)=([\d.]+)")


def rows(path):
    with open(path, "rb") as f:
        data = f.read()
    for line in data.decode("utf-8", "replace").splitlines():
        if "request done" not in line:
            continue
        q = {}
        for m in KV.finditer(line):
            try:
                q[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
        if "prompt_tokens" not in q:
            continue
        yield q


def med(vals):
    v = sorted(vals)
    if not v:
        return None
    i = len(v) // 2
    return v[i] if len(v) % 2 else (v[i - 1] + v[i]) / 2.0


def pct(vals, p):
    v = sorted(vals)
    if not v:
        return None
    k = min(len(v) - 1, int(round(p / 100.0 * (len(v) - 1))))
    return v[k]


def main():
    arg = sys.argv[1] if len(sys.argv) > 1 else None
    if arg == "-":
        data = sys.stdin.read()
        tmp = "/tmp/.tgbyw.stdin"
        open(tmp, "w").write(data)
        path = tmp
    elif arg:
        path = arg
    else:
        cands = sorted(glob.glob("/data/work/legion/logs/legion-4-*.log"),
                       key=os.path.getmtime)
        if not cands:
            print("no legion-4 log found")
            return 1
        path = cands[-1]

    b = {i: [] for i in range(len(LABEL))}          # tg tok/s
    pp = {i: [] for i in range(len(LABEL))}         # recomputed prompt tok/s
    qu = {i: [] for i in range(len(LABEL))}         # queue ms
    ct = {i: 0 for i in range(len(LABEL))}          # requests
    tok = {i: 0 for i in range(len(LABEL))}         # generated tokens
    hits = {i: 0 for i in range(len(LABEL))}        # cached_tokens > 0
    total = 0
    for q in rows(path):
        pt = int(q["prompt_tokens"])
        i = 0
        while i + 1 < len(DEPTH) and pt >= DEPTH[i + 1]:
            i += 1
        ct[i] += 1
        total += 1
        if q.get("cached_tokens", 0) > 0:
            hits[i] += 1
        tg = q.get("decode_tok_s", 0.0)
        if tg > 0:
            b[i].append(tg)
            tok[i] += int(q.get("completion_tokens", 0))
        ps = q.get("prefill_seconds", 0.0)
        fresh = pt - q.get("cached_tokens", 0)
        if ps > 0.001 and fresh > 0:
            pp[i].append(fresh / ps)
        if "queue_ms" in q:
            qu[i].append(q["queue_ms"])

    print("source: %s" % path)
    print("requests parsed: %d\n" % total)
    hdr = "%-9s %5s %6s %8s %8s %8s %9s %8s %7s" % (
        "window", "n", "gen", "tg_med", "tg_p10", "tg_max",
        "pp_med", "queue", "cache")
    print(hdr)
    print("-" * len(hdr))
    for i in range(len(LABEL)):
        if not ct[i]:
            continue
        v = b[i]
        print("%-9s %5d %6d %8s %8s %8s %9s %8s %6d%%" % (
            LABEL[i], ct[i], tok[i],
            "%.1f" % med(v) if v else "—",
            "%.1f" % pct(v, 10) if v else "—",
            "%.1f" % pct(v, 100) if v else "—",
            "%.0f" % med(pp[i]) if pp[i] else "—",
            "%.0f ms" % med(qu[i]) if qu[i] else "—",
            int(100.0 * hits[i] / ct[i])))
    allv = [x for i in b for x in b[i]]
    if allv:
        print("\nall depths: tg median %.1f · p10 %.1f · min %.2f · max %.1f · n=%d"
              % (med(allv), pct(allv, 10), min(allv), max(allv), len(allv)))
    print("note: tg comes from the engine's own decode_tok_s (per request), pp from "
          "(prompt-cached)/prefill_seconds; a depth with few completions is thin evidence.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
