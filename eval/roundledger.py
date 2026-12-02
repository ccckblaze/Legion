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

The second table is the split of what a round/step billed (`dense` / experts read on the device
and in place from host / prefill staging / KV on device and on the host tier) plus `steps`: the
number of model steps inside the bill. `steps` above 1 per round is the accounting answer to #459.26
ticket 11 - a round that bills 6.45 GB where the same sequence's whole-batch step bills 5.30 either
pays 1.15 GB of extra traffic or caught a neighbour's stages, and only the step count tells which.

The third table settles the step count by kind: `dec_*` is the target step (1 row per group, or the
verify rows), `dft_*` the MTP draft passes, and `bill` the merged figure the second table prints. A
round whose `steps` is 2 because `dft_steps` is 1 says the group that exits samples and drafts inside
the measured window - the bill is 2 steps of *work*, not 2 steps of the target. `over =
dec_steps/round` above 1 is what a neighbour's stages leaking into the window would look like.

usage: roundledger.py <log> [log ...]
"""
import datetime
import re
import statistics as st
import sys

TS = re.compile(r"^(\S+)  INFO piped round timing (.*)$")
SS = re.compile(r"^(\S+)  INFO decode step timing (.*)$")
KV = re.compile(r"(\w+)=([\d.eE+-]+)")


def ts(text):
    return datetime.datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%fZ")


def grab(line, pattern, needed):
    m = pattern.match(line)
    if not m:
        return None
    d = dict(KV.findall(m.group(2)))
    if any(k not in d for k in needed):
        return None
    d["_t"] = ts(m.group(1))
    return d


def read(path):
    rounds, steps = [], []
    for raw in open(path, "rb"):
        if b"timing" not in raw:
            continue
        text = raw.decode("utf-8", "replace")
        r = grab(text, TS, ("round_ms", "seqs"))
        if r:
            rounds.append(r)
            continue
        s = grab(text, SS, ("step_ms", "rows"))
        if s:
            steps.append(s)
    return rounds, steps


def split(name, recs, key, ms):
    """Bytes per billed unit, by where they came from, bucketed by window size."""
    if not recs or "dense_gb" not in recs[0]:
        return
    by = {}
    for r in recs:
        by.setdefault(int(float(r[key])), []).append(r)
    print("         bucket   n  %9s  steps  GB/tok   dense  exp_dev  exp_host  staged      kv  kv_host"
          % ms)
    for b in sorted(by):
        g = by[b]
        tok = b if key == "seqs" else 1
        n = len(g)
        med = lambda k: st.median([float(r[k]) for r in g])
        gb = med("decode_model_gb")
        print("         %6s %5d %9.2f %6.2f %7.2f %7.2f %7.2f %8.2f %7.2f %7.2f %8.2f" % (
            b, n, med(ms), med("steps"), gb / max(tok, 1),
            med("dense_gb"), med("exp_dev_gb"), med("exp_host_gb"),
            med("staged_gb"), med("kv_gb"), med("kv_host_gb")))


def report(name, recs, steps):
    split(name, recs, "seqs", "round_ms")
    split(name, steps, "rows", "step_ms")
    kinds(recs, steps)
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


def kinds(recs, steps):
    """The bill by kind of step: target vs draft, so a `steps` above 1 can be attributed."""
    for label, g, key, unit in (("round", recs, "seqs", "round"), ("step", steps, "rows", "step")):
        if not g or "dec_dense_gb" not in g[0]:
            continue
        print("         %s kind   n  dec_steps  dft_steps  steps/bill  dec_dense  dft_dense"
              "  dec_expd  dft_expd  expd_sum  expd/step" % label)
        by = {}
        for r in g:
            by.setdefault(int(float(r[key])), []).append(r)
        for b in sorted(by):
            c = by[b]
            n = len(c)
            med = lambda k: st.median([float(r[k]) for r in c]) if k in c[0] else 0.0
            ds, fs, ms = med("dec_steps"), med("dft_steps"), med("steps")
            dd, fd = med("dec_dense_gb"), med("dft_dense_gb")
            de, fe = med("dec_exp_dev_gb"), med("dft_exp_dev_gb")
            print("         %5s %5d %10.2f %10.2f %10.2f %10.2f %10.2f %9.2f %9.2f %9.2f %10.2f" % (
                b, n, ds, fs, ms / max(ds + fs, 1.0), dd, fd, de, fe, de + fe,
                (de + fe) / max(ds + fs, 1.0)))
        print("         %5s: dec+draft steps inside one bill; steps/bill ~1 means the merged steps "
              "count is the two kinds summed" % "")


def inflight(recs):
    """Does a round's bill grow with the steps in flight? (AC922 #459.28, ticket 11.)

    `steps` counts a step when it *leaves the last stage* (`pipe_round_close`: one per round),
    while the expert cache's traffic is credited by `credit_experts` for whatever ran since the
    last call. If `dense/step` stays flat while `exp_dev/step` grows with `in_flight`, the two
    counters are on different bases, and a round's GB/round is not the traffic one token pays -
    the 6.45 against 5.30 of #459.26 is then an accounting artefact, not 22% of extra reads.
    """
    if not recs or "dec_steps" not in recs[0]:
        return
    print("         in_flight split   n   infl  dec_steps  dense/tok  exp_dev/tok  kv/tok"
          "  exp_dev/step")
    by = {}
    for r in recs:
        by.setdefault(int(float(r["in_flight"])), []).append(r)
    for f in sorted(by):
        c = by[f]
        med = lambda k: st.median([float(r[k]) for r in c])
        seqs = med("seqs")
        ds = med("dec_steps") or 1.0
        print("         %14s %6d %6d %10.2f %10.2f %12.2f %7.2f %12.2f" % (
            f, len(c), f, ds,
            med("dec_dense_gb") / seqs, med("dec_exp_dev_gb") / seqs,
            med("dec_kv_gb") / seqs, med("dec_exp_dev_gb") / ds))


for path in sys.argv[1:]:
    rounds, steps = read(path)
    report(path.rsplit("/", 1)[-1].split(".")[0], rounds, steps)
    inflight(rounds)
