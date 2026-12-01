#!/usr/bin/env python3
"""Read the cold tier's hydrate upload ledger out of an engine log (AC922 #459.15).

`6972b90` logs one line per upload attempt:

    conv tier: hydrate upload blocks=<n> mb=<n> upload_ms=<n> take_ms=<n> pending=<bool>

`take_ms` is the engine thread waiting on the producer's read+verify; `upload_ms` is the
engine thread's own per-block, per-layer copies. The arm's whole point is which half holds the
wall, so this reports the split over a boot and per revival (a revival = the attempts up to the
step whose plan completed, or across an idle gap).

Usage: python3 hydratelog.py <log> [gap_s]
"""
import re
import sys
from collections import OrderedDict

LINE = re.compile(
    r"conv tier: hydrate upload.*?"
    r"blocks=(\d+)\s+mb=(\d+)\s+upload_ms=(\d+)\s+take_ms=(\d+)\s+pending=(\w+)"
)
STAMP = re.compile(r"^\S*\s*(\d{2}):(\d{2}):(\d{2})")


def seconds(line):
    m = STAMP.search(line)
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    gap = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    events = []
    with open(path, "rb") as fh:
        for raw in fh:
            line = raw.decode("utf-8", "replace")
            m = LINE.search(line)
            if not m:
                continue
            events.append(
                {
                    "t": seconds(line),
                    "blocks": int(m.group(1)),
                    "mb": int(m.group(2)),
                    "upload": int(m.group(3)),
                    "take": int(m.group(4)),
                    "pending": m.group(5),
                }
            )
    if not events:
        print("no `conv tier: hydrate upload` lines in %s" % path)
        return 1

    tot_b = sum(e["blocks"] for e in events)
    tot_mb = sum(e["mb"] for e in events)
    tot_up = sum(e["upload"] for e in events)
    tot_take = sum(e["take"] for e in events)
    print("attempts=%d blocks=%d mb=%d" % (len(events), tot_b, tot_mb))
    print("  upload_ms total %7d  (%.2f ms/block)" % (tot_up, tot_up / float(max(tot_b, 1))))
    print("  take_ms   total %7d  (%.2f ms/block)" % (tot_take, tot_take / float(max(tot_b, 1))))
    wall = tot_up + tot_take
    if wall:
        print("  split: engine copies %.0f%% / producer wait %.0f%%"
              % (100.0 * tot_up / wall, 100.0 * tot_take / wall))

    groups = OrderedDict()
    key = 0
    last = None
    for e in events:
        if last is not None and e["t"] is not None and (e["t"] - last) > gap:
            key += 1
        groups.setdefault(key, []).append(e)
        if e["pending"] == "false":
            key += 1
            last = None
        else:
            last = e["t"]
    print("revivals (gap %ds): %d" % (gap, len(groups)))
    print("  %-4s %7s %6s %9s %9s %11s" % ("#", "blocks", "mb", "upload_s", "take_s", "span"))
    for i, g in enumerate(groups.values()):
        b = sum(e["blocks"] for e in g)
        mb = sum(e["mb"] for e in g)
        up = sum(e["upload"] for e in g) / 1000.0
        tk = sum(e["take"] for e in g) / 1000.0
        span = "-"
        if g[0]["t"] is not None and g[-1]["t"] is not None:
            span = "%.1f s" % (g[-1]["t"] - g[0]["t"] + 1)
        print("  %-4d %7d %6d %9.1f %9.1f %11s" % (i + 1, b, mb, up, tk, span))
    return 0


if __name__ == "__main__":
    sys.exit(main())
