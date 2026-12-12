#!/usr/bin/env python3.11
"""rowcost.py - the marginal cost of the 2nd/3rd/4th deep row, from the engine's own round ledger.

usage: rowcost.py <log> <UTC-from> <UTC-to>

`piped round timing` carries, per round, the number of rows in the batch (`rows`), the round wall
(`round_ms`), the host-side submission inside it (`submit_ms`), and the bytes the round moved
(`dense_gb`, `exp_dev_gb`, `exp_host_gb`, `kv_gb`, `kv_host_gb`). Aggregate output in the deep band
saturates around C3 (#60.10m: out_tok_s 62.3 / 77.1 / 79.6 at C2 / C3 / C4), so the only question
worth asking about a saturating curve is whether the *round* got longer or the *rounds* got sparser.
Splitting round_ms by `rows` separates them:

  * round_ms/rows flat in k  -> the rows share the weight read perfectly; the ceiling is elsewhere
                                (admission, hydrate, submit), and the fix is scheduling
  * round_ms/rows rising in k -> a genuine per-row cost (multi-row QSA scoring, gather buffers,
                                host-tier expert reads) - the #60.4 `lend` family
  * rounds per second falling -> the scheduler is not filling rounds; it is the window shape

Time bounds are UTC as the log prints them (`2026-12-12T16:45`); the box writes UTC, the operator
reads CST (+8).
"""
import os
import re
import statistics
import sys
from collections import defaultdict

FIELDS = ["round_ms", "submit_ms", "dense_gb", "exp_dev_gb", "exp_host_gb", "kv_gb", "kv_host_gb",
          "decode_mem_roofline_pct", "decode_link_gb_s", "decode_model_gb"]
ROWRE = re.compile(r"piped round timing.*?group=(\d+) seqs=(\d+) rows=(\d+)")
NUMRE = re.compile(r"\bround=(\d+)")
TSTAMPRE = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+)Z")


def _secs(stamp):
    return (int(stamp[11:13]) * 3600 + int(stamp[14:16]) * 60 + int(stamp[17:19])
            + float("0." + stamp[20:]))


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    log, lo, hi = argv[0], argv[1], argv[2]
    if not os.path.exists(log):
        logs = os.path.dirname(log) or "."
        names = [f for f in os.listdir(logs) if f.startswith("legion-")]
        if not names:
            print("ROWCOST-FAIL no log at %s" % log)
            return 1
        log = os.path.join(logs, max(names, key=lambda f: os.path.getmtime(os.path.join(logs, f))))
    rows = defaultdict(list)
    groups = defaultdict(int)
    seqs = defaultdict(int)
    n_all = 0
    seen_first = None
    seen_last = None
    t_first = None
    t_last = None
    in_flight = defaultdict(int)
    with open(log, "r", errors="replace") as f:
        for line in f:
            if line[:19] < lo or line[:19] > hi + "z" or "piped round timing" not in line:
                continue
            m = ROWRE.search(line)
            if not m:
                continue
            n_all += 1
            cm = NUMRE.search(line)
            if cm is not None:
                cs = int(cm.group(1))
                if seen_first is None:
                    seen_first = cs
                seen_last = cs
            tm = TSTAMPRE.match(line)
            if tm is not None:
                if t_first is None:
                    t_first = _secs(tm.group(1))
                t_last = _secs(tm.group(1))
            fm = re.search(r"\bin_flight=(\d+)", line)
            if fm is not None:
                in_flight[int(fm.group(1))] += 1
            rec = []
            for name in FIELDS:
                mv = re.search(r"\b%s=([\d.]+)" % name, line)
                rec.append(float(mv.group(1)) if mv is not None else None)
            rows[int(m.group(3))].append(rec)
            groups[int(m.group(1))] += 1
            seqs[int(m.group(2))] += 1

    if not rows:
        print("ROWCOST-NONE no `piped round timing` in %s between %s and %s"
              % (os.path.basename(log), lo, hi))
        return 1
    print("rowcost log=%s span=%s..%s rounds=%d" % (os.path.basename(log), lo, hi, n_all))
    if n_all and seen_first is not None and t_first is not None and seen_last > seen_first:
        real = seen_last - seen_first + 1
        span = t_last - t_first
        period = span * 1e3 / real
        med = statistics.median([v[FIELDS.index("round_ms")] for v in rows[sorted(rows)[0]]
                                 if v[FIELDS.index("round_ms")] is not None]) if rows else 0.0
        allms = [v[FIELDS.index("round_ms")] for vals in rows.values() for v in vals
                 if v[FIELDS.index("round_ms")] is not None]
        if allms:
            med = statistics.median(allms)
        k = len([g for g in groups if groups[g] > 0])
        print("  ledger: real_rounds=%d sampled=%d span=%.1fs -> round_period=%.2f ms, "
              "round_ms_p50=%.2f -> DUTY=%.0f%% idle=%.2f ms/round; groups_logged=%d "
              "-> per-group step=%.2f ms (%.1f steps/s/stream); in_flight=%s"
              % (real, n_all, span, period, med, 100.0 * med / period, period - med, k,
                 period * max(k, 1), 1e3 / (period * max(k, 1)),
                 " ".join("%d:%d" % (a, b) for a, b in sorted(in_flight.items()))))
        print("  (a step exits ~2 tokens with MTP verify: stream tg ceiling at this duty = %.1f)"
              % (2e3 / (period * max(k, 1))))
    print("  rows     n   round_ms_p50    ms/row   submit_p50   exp_host_GB   kv_host_GB   roof_pct")
    floor = min(rows)
    base = None
    for k in sorted(rows):
        def col(name, vals):
            idx = FIELDS.index(name)
            out = [v[idx] for v in vals if v[idx] is not None]
            return statistics.median(out) if out else 0.0
        vals = rows[k]
        rm = col("round_ms", vals)
        per = rm / k
        if base is None:
            base = per
        print("  %4d %5d   %12.2f %9.2f %11.2f %12.4f %11.4f %10.1f   per-row x%.2f vs rows=%d"
              % (k, len(vals), rm, per, col("submit_ms", vals), col("exp_host_gb", vals),
                 col("kv_host_gb", vals), col("decode_mem_roofline_pct", vals),
                 per / base if base else 0.0, floor))
    print("  group share: %s" % " ".join("g%d:%d" % (g, c) for g, c in sorted(groups.items())))
    print("  seqs share:  %s" % " ".join("s%d:%d" % (s, c) for s, c in sorted(seqs.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
