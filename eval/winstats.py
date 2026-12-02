#!/usr/bin/env python3
"""Price the decode window: step milliseconds against rows in the window, from the engine's own
`decode step timing` lines (LEGION_DEBUG_STEP_TIMING >= 1; AC922 #459.23).

The warm aggregate is `rows / step_ms`, so an arm that wants to move it has to say which of the two
it moved. This buckets the sampled windows by row count and prints, per bucket, the median step, the
implied aggregate, and the bytes a step read - model bytes (weights + routed experts + KV) against
the device roofline and the host link. Two readings come out that nothing else gives:

  slope    least squares over the bucket medians, ms per extra row. `win` says a 4-row window runs
           72.9-77.4 tok/s against a 35.4 single stream; the slope is what that costs, and it is the
           number any window-shape prescription has to beat.
  bound    which wall a step is leaning on: `roof` = decode_mem_roofline_pct, `link` = the host
           bytes as a share of the C2C capacity, and `expert` = bytes per row, which is flat if the
           experts are shared across rows and grows if each row pays its own set.

With decoding groups in flight (`--pipeline-groups > 1`, the production shape) a step never reaches
`Worker::step`, so the table above is empty by construction and the rounds carry the whole window
ledger instead (#459.25): one round finishes one group's decode step, `seqs` tokens in `round_ms`,
so `agg` below is the engine-wide rate and `in_flight` the groups that divide a step's stage time.

usage: winstats.py <log> [c2c_gb_s_per_gpu]
"""
import re
import statistics as st
import sys

LINE = re.compile(r"INFO decode step timing (.*)$")
RLINE = re.compile(r"INFO piped round timing (.*)$")
KV = re.compile(r"(\w+)=([\d.eE+-]+)")
NEED = ("rows", "step_ms", "decode_model_gb", "decode_mem_gb_s",
        "decode_mem_roofline_pct", "decode_link_gb_s")
RNEED = ("seqs", "rows", "round_ms", "submit_ms", "in_flight", "decode_model_gb",
         "decode_mem_gb_s", "decode_mem_roofline_pct", "decode_link_gb_s")


def fit(xs, ys):
    """Least squares slope and intercept; (0, 0) when there is nothing to fit."""
    if len(xs) < 2:
        return 0.0, 0.0
    n = float(len(xs))
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    a = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return a, my - a * mx


def main(path, c2c):
    rows = []
    rounds = []
    for raw in open(path, "rb"):
        if b"step timing" not in raw and b"round timing" not in raw:
            continue
        text = raw.decode("utf-8", "replace")
        rm = RLINE.search(text)
        if rm:
            rd = dict(KV.findall(rm.group(1)))
            if all(k in rd for k in RNEED):
                rounds.append({k: float(rd[k]) for k in RNEED})
            continue
        m = LINE.search(raw.decode("utf-8", "replace"))
        if not m:
            continue
        d = dict(KV.findall(m.group(1)))
        try:
            rows.append({k: float(d[k]) for k in NEED})
        except KeyError:
            continue
    if not rows and not rounds:
        print("no step/round timing lines: boot with LEGION_DEBUG_STEP_TIMING=1 or higher")
        return 1
    if rounds:
        print("piped rounds (groups in flight: `Worker::step_piped`, one group's step per round)")
        print("%5s %5s %7s %9s %9s %8s %8s %9s %9s %8s %9s" % (
            "seqs", "rows", "n", "round_ms", "submit_ms", "agg", "GB/round", "GB/s_dev",
            "roof%", "GB/s_lk", "in_flight"))
        rbuckets = sorted({(int(r["seqs"]), int(r["rows"])) for r in rounds})
        rmed = {}
        for seqs, nr in rbuckets:
            g = [r for r in rounds if int(r["seqs"]) == seqs and int(r["rows"]) == nr]
            ms = sorted(r["round_ms"] for r in g)
            n = len(g)
            rmed[(seqs, nr)] = st.median(ms)
            print("%5d %5d %7d %9.2f %9.2f %8.2f %8.2f %9.1f %9.1f %8.1f %9.1f" % (
                seqs, nr, n, st.median(ms), st.median([r["submit_ms"] for r in g]),
                seqs * 1000.0 / st.median(ms),
                st.median([r["decode_model_gb"] for r in g]),
                st.median([r["decode_mem_gb_s"] for r in g]),
                st.median([r["decode_mem_roofline_pct"] for r in g]),
                st.median([r["decode_link_gb_s"] for r in g]),
                st.median([r["in_flight"] for r in g])))
        rx = sorted({nr for _, nr in rbuckets if nr >= 1})
        if len(rx) > 1:
            xs = [float(nr) for nr in rx]
            ys = [st.median([r["round_ms"] for r in rounds if int(r["rows"]) == nr]) for nr in rx]
            a, c = fit(xs, ys)
            print("round slope %.2f ms per extra row (intercept %.1f ms)" % (a, c))
        tot = sum(seqs * 1000.0 / m for (seqs, _nr), m in rmed.items()) / max(len(rmed), 1)
        print("round-weighted agg (median of buckets) %.1f tok/s over %d rounds" % (
            tot, len(rounds)))
        print("")
    print("%5s %7s %8s %8s %9s %9s %8s %9s" % (
        "rows", "n", "ms_med", "agg", "ms_p90", "GB/s_dev", "roof%", "GB/s_link"))
    if not rows:
        print("  (no `decode step timing` lines: every step ran pipelined)")
        return 0
    buckets = sorted({int(r["rows"]) for r in rows})
    med = {}
    for b in buckets:
        g = [r for r in rows if int(r["rows"]) == b]
        ms = sorted(r["step_ms"] for r in g)
        n = len(g)
        ms_med = st.median(ms)
        med[b] = ms_med
        print("%5d %7d %8.2f %8.2f %8.2f %9.1f %8.1f %9.1f" % (
            b, n, ms_med, b * 1000.0 / ms_med, ms[int(0.9 * (n - 1))],
            st.median([r["decode_mem_gb_s"] for r in g]),
            st.median([r["decode_mem_roofline_pct"] for r in g]),
            st.median([r["decode_link_gb_s"] for r in g])))
    xs = [b for b in buckets if b >= 1 and b in med]
    a, c = fit([float(b) for b in xs], [med[b] for b in xs])
    print("\nslope %.2f ms per extra row (intercept %.1f ms at 0 rows); r-free fit over %d buckets" % (
        a, c, len(xs)))
    if xs:
        base = med[min(xs)] / min(xs)
        print("per-row bytes: " + "  ".join(
            "n=%d %.2f GB/step/row" % (b, st.median([r["decode_model_gb"] for r in rows
                                                    if int(r["rows"]) == b]) / b)
            for b in xs))
        if c2c:
            for b in xs:
                g = [r for r in rows if int(r["rows"]) == b]
                lk = st.median([r["decode_link_gb_s"] for r in g])
                print("  n=%d link %.1f GB/s = %.0f%% of C2C capacity (%.1f GB/s x %d GPU)" % (
                    b, lk, 100.0 * lk / (c2c * max(xs)), c2c, max(xs)))
                break
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.0))
