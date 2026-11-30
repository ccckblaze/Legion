"""Price the lend -> restore -> refill cycle from engine logs, using TIMESTAMP PAIRING.

Read the source before trusting the numbers: `ms=` on these lines is `t.elapsed()` of the *call*
(lm.rs:8977 for the restore, and the same idiom for the lend), i.e. the synchronous handback cost,
NOT how long the cache stayed borrowed. The state duration has to come from the gap between the
`expert cache lent ...` line and the next `expert cache restored, refilling` line, and the refill
window has to come from when hit_rate climbs back after that line.

    <ts> INFO expert cache lent to a long prompt ms=9.84        <- borrow starts
    ...decode pays host reads while borrowed...
    <ts> INFO expert cache restored, refilling ms=4.66          <- handback (sync cost), refill starts
    <ts> INFO expert cache, last 512 logged steps hit_rate=0.49 <- warm again (ramp target)

usage: backfill.py <log> [more...]
"""
import re
import statistics
import sys
from datetime import datetime, timedelta

TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+)Z")
LENT = re.compile(r"expert cache lent to a long prompt ms=([0-9.]+)")
REST = re.compile(r"expert cache restored, refilling ms=([0-9.]+)(.*)")
HIT = re.compile(r"expert cache.*?hit_rate=([0-9.]+)\s+swaps=(\d+)")
DEV = re.compile(r"expert cache lent device=(\w+)")


def parse(path):
    events = []          # (dt, kind, detail)
    hits = []            # (dt, hit_rate)
    cur = None
    for line in open(path, errors="replace"):
        m = TS.match(line)
        if m:
            cur = datetime.strptime(m.group(1)[:26], "%Y-%m-%dT%H:%M:%S.%f")
        if DEV.search(line):
            continue
        l = LENT.search(line)
        if l:
            events.append((cur, "lend", float(l.group(1))))
            continue
        r = REST.search(line)
        if r:
            events.append((cur, "restore", float(r.group(1))))
            continue
        h = HIT.search(line)
        if h:
            hits.append((cur, float(h.group(1))))
    return events, hits


def main():
    for path in sys.argv[1:]:
        events, hits = parse(path)
        print("== %s  (%d lend/restore lines, %d hit_rate samples)" % (
            path.split("/")[-1], len(events), len(hits)))
        if not events:
            continue
        # pair: each lend is closed by the next restore
        borrows, refills = [], []
        open_lend = None
        sync_l, sync_r = [], []
        for dt, kind, ms in events:
            if kind == "lend":
                sync_l.append(ms)
                if open_lend is None:
                    open_lend = dt
            else:
                sync_r.append(ms)
                if open_lend is not None:
                    borrows.append((open_lend, (dt - open_lend).total_seconds()))
                    open_lend = None
                refills.append((dt, hits))
        span = (events[-1][0] - events[0][0]).total_seconds()
        if borrows:
            d = sorted(b[1] for b in borrows)
            tot = sum(d)
            print("   borrowed state: n=%d  med=%.1fs p90=%.1fs max=%.1fs  total=%.0fs = %.1f%% of %.0fs" % (
                len(d), statistics.median(d), d[int(0.9 * (len(d) - 1))], max(d), tot,
                100.0 * tot / span if span else 0, span))
        print("   sync call cost: lend med=%.1fms  restore med=%.2fms  (these are NOT state durations)" % (
            statistics.median(sync_l) if sync_l else -1,
            statistics.median(sync_r) if sync_r else -1))
        # refill window: after each restore, time until hit_rate is back at the boot high
        if hits:
            hi = max(h for _, h in hits)
            ramps = []
            for dt, _ in refills:
                after = [(t, h) for t, h in hits if t >= dt]
                if len(after) < 2:
                    continue
                base = after[0][1]
                if base >= hi - 0.03:
                    continue
                back = next((t for t, h in after if h >= hi - 0.03), None)
                ramps.append(((back - dt).total_seconds() if back else None, base))
            done = [r[0] for r in ramps if r[0] is not None]
            print("   post-restore cold->warm: episodes %d, recovered %d, med %.0fs, max %.0fs (target hi=%.3f)" % (
                len(ramps), len(done), statistics.median(done) if done else -1,
                max(done) if done else -1, hi))
            if ramps:
                print("   deepest dips: %s" % ", ".join("%.3f" % b for _, b in sorted(ramps, key=lambda x: x[1])[:4]))


main()
