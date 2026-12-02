#!/usr/bin/env python3
"""The pipelined round ledger, with the one column `winstats.py` cannot have: the wall period.

A round's `round_ms` is the time the engine spent inside it; the engine's rate is set by the
period between rounds, and everything between them (admission, the outbox flush, the wait for a
token to arrive) is a bubble that no in-round counter can see. So per bucket this prints both:
`period_ms` is the median gap between consecutive round lines (the same shape, so consecutive
lines of a bucket are consecutive rounds of it), `duty` the share of the span covered by
`round_ms`, and the two aggregates - one per in-round time, one per wall period. `agg_wall` is
the number a ladder's `sum(tg)` sees; if it disagrees with `agg_round`, the difference is
outside the round, and that is where the arm has to be cut.

usage: roundledger.py <log> [log ...]
"""
import datetime
import re
import statistics as st
import sys

TS = re.compile(r"^(\S+)  INFO piped round timing (.*)$")
KV = re.compile(r"(\w+)=([\d.eE+-]+)")


def ts(text):
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%fZ")


def read(path):
    out = []
    for raw in open(path, "rb"):
        if b"piped round timing" not in raw:
            continue
        m = TS.match(raw.decode("utf-8", "replace"))
        if not m:
            continue
        d = dict(KV.findall(m.group(2)))
        if "round_ms" not in d or "seqs" not in d:
            continue
        d["_t"] = ts(m.group(1))
        out.append(d)
    return out


def report(name, recs):
    if not recs:
        print("%-8s no `piped round timing` lines (groups never formed: whole steps ran)" % name)
        return
    by = {}
    for r in recs:
        by.setdefault(int(float(r["seqs"])), []).append(r)
    print("%-8s seqs      n  period_ms  round_ms  submit  duty%%  agg_round  agg_wall  GB/round  GB/tok  roof%%  infl"
          % name)
    for seqs in sorted(by):
        g = sorted(by[seqs], key=lambda r: r["_t"])
        n = len(g)
        per = [(b["_t"] - a["_t"]).total_seconds() * 1e3 for a, b in zip(g, g[1:])]
        per = [p for p in per if 0 < p < 2000]
        rnd = [float(r["round_ms"]) for r in g]
        sub = [float(r["submit_ms"]) for r in g]
        gb = [float(r["decode_model_gb"]) for r in g]
        span = (g[-1]["_t"] - g[0]["_t"]).total_seconds() + (rnd[-1] / 1000.0)
        duty = 100.0 * sum(rnd) / (span * 1000.0) if span > 0 else 0.0
        pm = st.median(per) if per else 0.0
        print("%-8s %4d %7d %10.2f %9.2f %7.2f %6.1f %10.1f %9.1f %9.2f %7.2f %6.1f %5.1f" % (
            "", seqs, n, pm, st.median(rnd), st.median(sub), duty,
            seqs * 1000.0 / st.median(rnd) if rnd else 0.0,
            seqs * 1000.0 / pm if pm else 0.0,
            st.median(gb), st.median(gb) / seqs,
            st.median([float(r["decode_mem_roofline_pct"]) for r in g]),
            st.median([float(r["in_flight"]) for r in g])))


for path in sys.argv[1:]:
    report(path.rsplit("/", 1)[-1].split(".")[0], read(path))
