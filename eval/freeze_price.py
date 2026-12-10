"""What one boot's decode-wall grants actually cost in admission wall clock (S80).

Reads `decode wall rounds` (LEGION_DEBUG_STEP_TIMING) and the `request done` queue_ms on the same
axis: each grant's cost is rounds x a modelled round (~25 ms + ~25 ms/row, per decode_interleave's
own note) clipped by the step's budget, because wall_rounds spends the budget by timing rounds as
they go. The point is to price the cap against the queue, not to argue about it: a grant is only
worth keeping if its seconds are small next to what resident-window admission already charges.

usage: python3.11 eval/freeze_price.py <legion-4 log>
"""
import re, sys, calendar, datetime
p = sys.argv[1]
firings = []
done = []
pat_f = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d).*decode wall rounds step_ms=(\d+) budget_ms=(\d+) rounds=(\d+) rows=(\d+)')
pat_d = re.compile(r'^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d).*request done.*queue_ms=(\d+)')
for line in open(p, errors="replace"):
    m = pat_f.match(line)
    if m:
        firings.append((calendar.timegm(datetime.datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S").timetuple()),
                        int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))))
    d = pat_d.match(line)
    if d:
        done.append((calendar.timegm(datetime.datetime.strptime(d.group(1), "%Y-%m-%dT%H:%M:%S").timetuple()),
                     int(d.group(2))))
print("firings=%d  done=%d" % (len(firings), len(done)))
tot = 0.0
for t, s, b, r, rows in firings:
    # rounds cost ~ (25 + 25*rows) ms each, bounded by the budget: measure what actually ran
    est = min(b, r * (25 + 25 * rows)) / 1000.0
    tot += est
    near = [q for (tt, q) in done if abs(tt - t) <= 120]
    print("  %s rows=%d step=%dms budget=%ds rounds=%d est_freeze=%.0fs | queue_ms within 120s: n=%d max=%s"
          % (datetime.datetime.utcfromtimestamp(t).strftime("%H:%M:%S"), rows, s, b // 1000, r, est,
             len(near), max(near) if near else "-"))
print("total estimated admission freeze: %.0f s" % tot)
qs = sorted(q for _, q in done)
if qs:
    print("boot queue_ms: p50=%d p90=%d p99=%d max=%d (n=%d)" %
          (qs[len(qs)//2], qs[int(len(qs)*.9)], qs[min(int(len(qs)*.99), len(qs)-1)], qs[-1], len(qs)))
