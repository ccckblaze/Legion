#!/usr/bin/env python3
"""What a revive actually costs in the queue: hydrate group vs the rest, from one boot log.

usage: revive-queue.py <boot.log> [<boot.log> ...]

The cold tier's per-revive tax lands in `queue_ms` (admission to first step), not in `seconds`
(the steps after that), so a depth-bucketed view hides it: revived requests are the short ones,
and their tax is a constant. Group by "a `conv tier: hydrated` line falls within +-2 s of the
request's admission moment" - the reading that established the 1.01 s constant (AC922 SS445.6) -
and print the bands. Admission moment = log stamp - `seconds` - `queue_ms`.

Numbers and labels only; this never prints model text.
"""
import re
import sys
from datetime import datetime, timedelta

HYD = re.compile(r"conv tier: hydrated blocks=(\d+) tokens=(\d+)")
QUEUE = re.compile(r"\bqueue_ms=([\d.]+)")
PROMPT = re.compile(r"\bprompt_tokens=(\d+)")
CACHED = re.compile(r"\bcached_tokens=(\d+)")
SEC = re.compile(r"\bseconds=([\d.]+)")
TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?:\.(\d+))?Z")
WINDOW = timedelta(seconds=2)


def stamp_of(line):
    """The line's own log timestamp, microseconds widened to six digits for strptime."""
    m = TS.match(line)
    if not m:
        return None
    return datetime.strptime(m.group(1) + "." + (m.group(2) or "0").ljust(6, "0"),
                             "%Y-%m-%dT%H:%M:%S.%f")


def pct(xs, q):
    if not xs:
        return float("nan")
    s = sorted(xs)
    i = q * (len(s) - 1)
    lo = int(i)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def band(name, xs):
    if not xs:
        return "%-12s n=0" % name
    return "%-12s n=%-4d p10=%8.1f p50=%8.1f p90=%9.1f max=%9.1f" % (
        name, len(xs), pct(xs, 0.10), pct(xs, 0.50), pct(xs, 0.90), max(xs))


def one(path):
    hydrates = []
    requests = []
    for line in open(path, errors="replace"):
        stamp = stamp_of(line)
        if stamp is None:
            continue
        if "conv tier: hydrated" in line:
            m = HYD.search(line)
            if m:
                hydrates.append((stamp, int(m.group(1)), int(m.group(2))))
            continue
        q = QUEUE.search(line)
        p = PROMPT.search(line)
        c = CACHED.search(line)
        s = SEC.search(line)
        if not q or not p or not c or not s:
            continue
        queue = float(q.group(1)) / 1000.0
        admission = stamp - timedelta(seconds=float(s.group(1))) - timedelta(seconds=queue)
        requests.append((float(q.group(1)), int(p.group(1)), int(c.group(1)), admission))
    print("== %s: %d hydrate events, %d requests" % (path, len(hydrates), len(requests)))
    for stamp, blocks, tokens in hydrates[:12]:
        print("   hydrate %s blocks=%d tokens=%d" % (stamp.strftime("%H:%M:%S"), blocks, tokens))
    def is_revive(row):
        queue_ms, _prompt, _cached, admission = row
        # The `hydrated` line is stamped when hydration *finishes*, and the request that waited
        # for it sits in the queue from `admission` for `queue_ms`: the event belongs to the
        # interval, not to either endpoint. A +-2 s band around admission alone missed both
        # 2.1 s revives in the first run of this script, which is the whole point of it.
        return any(admission - WINDOW <= when <= admission + timedelta(milliseconds=queue_ms) + WINDOW
                   for when, _blocks, _tokens in hydrates)
    near = [r for r in requests if is_revive(r)]
    far = [r for r in requests if not is_revive(r)]
    print("   " + band("hydrate", [r[0] for r in near]))
    print("   " + band("no-hydrate", [r[0] for r in far]))
    if near:
        print("   hydrate group: median prompt=%d cached=%d" % (
            int(pct([r[1] for r in near], 0.5)), int(pct([r[2] for r in near], 0.5))))
        # The tax itself is the tight floor of this group, not its tail: a deep-window request
        # can also be queued for admission (`--resident-window-budget`, AC922 #418) and land in
        # the same group. Counting the band separates the two - the band is byte-independent,
        # the tail is not.
        intax = [r for r in near if 900.0 <= r[0] <= 1100.0]
        print("   tax band 0.9-1.1 s: %d of %d, median prompt there = %s" % (
            len(intax), len(near),
            "%d" % pct([r[1] for r in intax], 0.5) if intax else "-"))
    return len(near)


def main():
    if len(sys.argv) < 2:
        sys.stderr.write(__doc__)
        return 2
    for path in sys.argv[1:]:
        one(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
