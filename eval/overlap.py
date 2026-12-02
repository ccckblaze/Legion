#!/usr/bin/env python3
"""How many rows really shared a decode window, read off the engine's own intervals.

A client-side `overlap = sum(gen/tg) / wall` is wrong by whatever the client spent building and
uploading the prompt: at 261K that is seconds per row, and it made a 4-row storm look like 1.85
rows in the window when the engine's timestamps say 2.73. This reads `request done` lines only:
a row's decode interval is [end - completion_tokens/decode_tok_s, end], both from the server, so
the number is the engine's, not the harness's.

A ladder is several storms, so they must be cut apart first. The cut is made where the decode
timeline is idle: sort rows by start, walk them keeping the furthest end seen so far, and open a
new burst when the next row starts more than GAP seconds after that end. Measured on this box,
rows inside a storm start 1-3 s apart and their intervals overlap, so the running end is never
behind; the idle hole between storms is 6-12 s. Any GAP in 2-5 separates them cleanly. (An earlier
version compared each start against the *last row's* end, which is negative whenever rows overlap,
so a five-storm ladder came out as one 17-row burst and ov/n meant nothing.)

usage: overlap.py <log> [--min-ptok N] [--min-ctok N] [gap]   # gap default 3 s
"""
import datetime
import re
import sys

LINE = re.compile(r"^(\S+)\s+INFO request done (.*)$")
KV = re.compile(r"(\w+)=([\d.eE+-]+)")


def parse(path, min_ptok, min_ctok, gap):
    rows = []
    with open(path, "rb") as fh:
        for raw in fh:
            line = raw.decode("utf-8", "replace").strip()
            m = LINE.match(line)
            if not m:
                continue
            d = dict(KV.findall(m.group(2)))
            try:
                ptok = float(d["prompt_tokens"])
                ctok = float(d["completion_tokens"])
                tg = float(d["decode_tok_s"])
                sec = float(d["seconds"])
                q = float(d.get("queue_ms", 0.0)) / 1e3
            except (KeyError, ValueError):
                continue
            if ptok < min_ptok or ctok < min_ctok or tg <= 0:
                continue
            end = datetime.datetime.strptime(m.group(1)[:26], "%Y-%m-%dT%H:%M:%S.%f")
            dsec = ctok / tg
            rows.append({"start": end - datetime.timedelta(seconds=dsec), "end": end,
                         "dsec": dsec, "tg": tg, "sec": sec, "queue": q, "ptok": ptok,
                         "ctok": ctok})
    rows.sort(key=lambda r: r["start"])
    bursts, cur, busy = [], [], None
    for r in rows:
        if cur and (r["start"] - busy).total_seconds() > gap:
            bursts.append(cur)
            cur = []
        cur.append(r)
        busy = r["end"] if busy is None or r["end"] > busy else busy
    if cur:
        bursts.append(cur)
    return bursts


def concurrency(burst):
    pts = sorted({r["start"] for r in burst} | {r["end"] for r in burst})
    acc = 0.0
    for a, b in zip(pts, pts[1:]):
        c = sum(1 for r in burst if r["start"] <= a and r["end"] >= b)
        acc += c * (b - a).total_seconds()
    return acc


def main():
    path = sys.argv[1]
    args = [a for a in sys.argv[2:] if not a.startswith("--")]
    gap = float(args[0]) if args else 3.0
    min_ptok, min_ctok = 200000.0, 100.0
    for a in sys.argv[2:]:
        if a.startswith("--min-ptok"):
            min_ptok = float(a.split("=")[1])
        elif a.startswith("--min-ctok"):
            min_ctok = float(a.split("=")[1])
    print("%-5s %7s %7s %8s %6s %8s %7s %7s  %s" % ("rows", "sumdec", "wall", "overlap", "ov/n",
                                                     "window", "agg", "q_max", "per-row tg"))
    for burst in parse(path, min_ptok, min_ctok, gap):
        n = len(burst)
        ds = sum(r["dsec"] for r in burst)
        wall = (max(r["end"] for r in burst) - min(r["start"] for r in burst)).total_seconds()
        ov = concurrency(burst) / wall if wall else 0.0
        ctok = sum(r["ctok"] for r in burst)
        print("%-5d %7.2f %7.2f %8.2f %6.2f %8.1f %7.2f %7.2f  %s" % (
            n, ds, wall, ov, ov / n, sum(r["tg"] for r in burst), ctok / wall if wall else 0.0,
            max(r["queue"] for r in burst),
            "/".join("%.1f" % r["tg"] for r in burst)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
