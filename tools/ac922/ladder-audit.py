#!/usr/bin/env python3
"""Recompute a ladder from the log itself, so a fixture's own bookkeeping cannot size an arm.

usage: ladder-audit.py <ladder.out> <boot.log>

aggbench.py identifies its requests by prompt shape plus a completion floor, and a stream whose
generation stopped early (the model can end a synthetic passage after ~400 tokens) then falls out of
its own count: an arm measured `agg 158.9` while two of its eight streams were simply not summed.
This reads the arm windows straight from the ladder's own `[HH:MM:SS]` prefixes plus `wall_s`, takes
every `request done` inside the window whose prompt is within +-25% of the arm's WIN, and reports the
sum. Anything in the window outside that band is foreign traffic and is counted separately, which is
the check that the lane was clean.

Log stamps are UTC while the lane names its log with the box's local time, so the offset comes from
the filename against the file's own first line - never from the machine's timezone, which is exactly
the kind of thing a measurement should not assume.
"""
import json
import re
import sys
from datetime import datetime, timedelta

LADDER, LOG = sys.argv[1], sys.argv[2]

STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})")
DONE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\S*Z\s+INFO request done"
                  r".*?prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
                  r".*?queue_ms=([\d.]+).*?seconds=([\d.]+).*?prefill_seconds=([\d.]+)"
                  r"(?: decode_tok_s=([\d.]+))?")
ARM = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\] (\{.*)$")


def main():
    rows = []
    first_log = None
    for line in open(LOG, errors="ignore"):
        if first_log is None:
            # The engine writes its `legion starting` line within a second of the lane creating the
            # file, and the file name carries the lane's local clock. Anchoring on the first
            # `request done` instead was 35 s late, which is enough to hand one arm's requests to
            # the arm before it.
            head = STAMP.match(line)
            if head:
                first_log = datetime.strptime(head.group(1), "%Y-%m-%dT%H:%M:%S")
        m = DONE.match(line)
        if m is None:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S")
        rows.append((t, int(m.group(2)), int(m.group(3)), int(m.group(4)),
                     float(m.group(5)) / 1000.0, float(m.group(6)), float(m.group(7)),
                     float(m.group(8) or 0.0)))
    if not rows:
        print("no request done lines in", LOG)
        return

    # The ladder stamps are wall-clock on the box; anchor them to the log's UTC stamps with the
    # offset implied by the boot: the first arm of a fresh boot cannot start before the engine
    # logged, so compare the clock parts (hours/minutes/seconds) at the same anchor.
    # `legion-4-YYYYMMDD-HHMMSS.log` is created by the lane at local time; the engine's first line
    # is the same instant in UTC. Round the difference to whole minutes: the file is opened a second
    # or two before the first write, and no lane runs on a half-hour timezone.
    name = re.search(r"(\d{8})-(\d{6})", LOG)
    if name is None:
        print("cannot take the local clock from the log name; pass the boot log itself")
        return
    boot_local = datetime.strptime(name.group(1) + name.group(2), "%Y%m%d%H%M%S")
    delta = first_log - boot_local
    offset = timedelta(seconds=round(delta.total_seconds() / 60.0) * 60)
    print("log=%s first_line=%s boot_name=%s offset=%s" % (
        LOG.split("/")[-1], first_log.isoformat(), boot_local.isoformat(), offset))
    out = []
    for line in open(LADDER, errors="ignore"):
        m = ARM.match(line.rstrip("\n"))
        if m is None:
            continue
        stamp, payload = m.groups()
        d = json.loads(payload)
        # A bare HH:MM:SS has no date, and 1900 would put every window before every log line, so
        # take the day from the boot. A ladder that crosses local midnight would need the next day;
        # it is bounded by two hours here, and a rollover would show as own=0 across the board.
        t0 = datetime.strptime(boot_local.strftime("%Y%m%d") + " " + stamp, "%Y%m%d %H:%M:%S") + offset
        t1 = t0 + timedelta(seconds=d["wall_s"])
        w1 = timedelta(seconds=1)
        own = [r for r in rows if t0 - w1 <= r[0] <= t1 + w1
               and abs(r[1] - d["win"]) <= 0.25 * d["win"]]
        forgn = [r for r in rows if t0 - w1 <= r[0] <= t1 + w1 and r not in own]
        agg = sum(r[7] for r in own)
        cold = sum(1 for r in own if r[2] == 0)
        out.append((d["label"], d["C"], d["win"], len(own), cold, round(agg, 1),
                    round(sorted(r[7] for r in own)[len(own) // 2], 1) if own else 0.0,
                    round(min(r[7] for r in own), 1) if own else 0.0,
                    len(forgn), d["agg_tok_s"], d["other"]))
    print("%-10s %2s %7s %6s %5s %8s %7s %7s %6s | %8s %5s" % (
        "arm", "C", "win", "own", "cold", "agg", "p50", "min", "foreign", "as-run", "as-other"))
    for r in out:
        print("%-10s %2d %7d %6d %5d %8.1f %7.1f %7.1f %6d | %8s %5d" % r)
    print("\nagg = sum of the arm's own decode_tok_s; foreign = request-done lines in the window")
    print("that are not this arm's shape (any non-zero number voids the arms around it).")


if __name__ == "__main__":
    main()
