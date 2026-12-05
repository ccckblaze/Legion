"""Read the `admission waited` lines one boot emitted: where a queued request actually spent its time.

The engine logs one line per request admitted after waiting a second or more (src/engine/lm.rs):

  admission waited queue_ms=7243 pop_ms=6890 place_ms=353 first_pop_ms=12 last_wait=kv-blocks hydrated=true prompt=183120

`pop_ms` is the queue's own hold - parking, the window budget, room in the batch; `place_ms` is the
pool's: KV blocks it had to reclaim, or the cold-tier hydrate gate. They need different fixes, and
S66 could not tell them apart for a whole 5.8 h boot. `first_pop_ms` says how long before the queue
first tried the request at all, which separates "never looked" from "looked and was refused".

usage: admitbill.py <legion log> [...]
"""
import re
import statistics
import sys

LINE = re.compile(r"admission waited queue_ms=(\d+) pop_ms=(\d+) place_ms=(\d+) "
                  r"first_pop_ms=(\d+) last_wait=(\S+) hydrated=(\S+) prompt=(\d+)")


def pct(v, p):
    if not v:
        return float("nan")
    s = sorted(v)
    return s[min(len(s) - 1, int(round(p * (len(s) - 1))))]


def report(path):
    rows = [m.groups() for m in (LINE.search(ln) for ln in open(path, errors="ignore")) if m]
    print("== %s: %d waited admissions" % (path, len(rows)))
    if not rows:
        return
    q = [int(r[0]) for r in rows]
    pop = [int(r[1]) for r in rows]
    place = [int(r[2]) for r in rows]
    first = [int(r[3]) for r in rows]
    print("   queue_ms  p50 %7.0f  p90 %7.0f  max %7.0f" % (pct(q, .5), pct(q, .9), max(q)))
    print("   pop_ms    p50 %7.0f  p90 %7.0f  max %7.0f" % (pct(pop, .5), pct(pop, .9), max(pop)))
    print("   place_ms  p50 %7.0f  p90 %7.0f  max %7.0f" % (pct(place, .5), pct(place, .9), max(place)))
    print("   first_pop p50 %7.0f  p90 %7.0f  max %7.0f" % (pct(first, .5), pct(first, .9), max(first)))
    # the last refusal before it got in is the cheapest attribution; the share of total time says
    # the same thing weighted by cost, which is what a fix has to beat
    why = {}
    for r in rows:
        d = why.setdefault(r[4], [0, 0])
        d[0] += 1
        d[1] += int(r[0])
    for k, (n, ms) in sorted(why.items(), key=lambda kv: -kv[1][1]):
        print("   last_wait %-13s n=%-4d %5.1f %% of waited time" % (k, n, 100.0 * ms / sum(q)))
    hyd = sum(1 for r in rows if r[5] == "true")
    print("   hydrated=true n=%d (%.0f %% of waited)" % (hyd, 100.0 * hyd / len(rows)))
    deep = [int(r[0]) for r in rows if int(r[6]) >= 100000]
    shal = [int(r[0]) for r in rows if int(r[6]) < 100000]
    print("   prompt>=100K queue p50 %7.0f (n=%d)   <100K p50 %7.0f (n=%d)"
          % (pct(deep, .5), len(deep), pct(shal, .5), len(shal)))


for a in sys.argv[1:] or ["/data/work/legion/logs/latest.log"]:
    report(a)
