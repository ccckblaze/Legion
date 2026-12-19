"""Read the wall ladder: one table per pass, and the exchange rate between the two currencies.

Usage: python3.11 eval/wallread.py f5/wallmix/rounds.json [f5/wallmix2/rounds.json ...]

A decode token and a prompt token are not the same work, so the budget is never read as one number.
`credits/s` is what the rows already in the window produced; `prefill Gb/s` is the weight traffic the
prompt work advanced (bytes, because a prompt the box cut short has no token count, and within one
boot one model and one shape the bytes/token factor is constant, so a ratio of byte rates is a ratio
of token rates). The exchange column then says how many decode tokens each gigabyte of forgone prompt
work bought, which is the only number that can be compared against the cost of a late prompt.
"""
import json
import statistics
import sys

for path in sys.argv[1:]:
    rec = json.load(open(path))
    print("== %s" % path)
    print("   %5s %6s %8s %8s %10s %10s %6s %6s %7s %9s %7s" % (
        "share", "box_s", "credits", "cred/s", "pre GB/s", "dec GB/s", "grants", "rounds",
        "round ms", "landed", "drain s"))
    for r in rec:
        lg = r["ledger"]
        print("   %5s %6.0f %8d %8.2f %10.1f %10.1f %6s %6s %7.0f %5s/%s %6s" % (
            r["arm"], r["box_s"], r["dec_credits"], r["agg_credits_per_s"],
            (r["prefill_Mb_s"] or 0) / 1e3, (r["decode_Mb_s"] or 0) / 1e3,
            lg["grants"], lg["rounds"], lg["ms"] or 0,
            r["cold_landed"], len(r["cold"]),
            ("cap " if r.get("box_capped") else "") + str(r.get("drain_s"))))
    z = [r for r in rec if r["arm"] == "0"]
    for arm in sorted({r["arm"] for r in rec} - {"0"}, key=int):
        a = [r for r in rec if r["arm"] == arm]
        if not z or not a:
            continue
        c0, c1 = statistics.median(r["agg_credits_per_s"] for r in z), statistics.median(
            r["agg_credits_per_s"] for r in a)
        p0 = statistics.median(r["prefill_Mb_s"] or 0 for r in z) / 1e3
        p1 = statistics.median(r["prefill_Mb_s"] or 0 for r in a) / 1e3
        b0 = statistics.median((r["prefill_Mb_s"] or 0) + (r["decode_Mb_s"] or 0) for r in z) / 1e3
        b1 = statistics.median((r["prefill_Mb_s"] or 0) + (r["decode_Mb_s"] or 0) for r in a) / 1e3
        box = statistics.median(r["box_s"] for r in a)
        per = statistics.median(r["ledger"]["grants"] or 0 for r in a)
        rnd = statistics.median(r["ledger"]["rounds"] or 0 for r in a)
        ms = statistics.median(r["ledger"]["ms"] or 0 for r in a)
        print("   share %s vs 0: credits %.2f -> %.2f (%+.1f %%) | prefill %.1f -> %.1f GB/s "
              "(%+.1f %%) | all weight bytes %.1f -> %.1f (%+.1f %%) | %s grants, %.0f rounds, "
              "%.0f ms of the %.0f s box, %.0f ms per round"
              % (arm, c0, c1, (c1 / c0 - 1) * 100 if c0 else float("nan"), p0, p1,
                 (p1 / p0 - 1) * 100 if p0 else float("nan"), b0, b1,
                 (b1 / b0 - 1) * 100 if b0 else float("nan"), per, rnd, ms, box,
                 ms / rnd if rnd else 0))
        if p0 > p1 and c1 > c0:
            print("      exchange: %.1f credits per GB of prompt work forgone; the box bought "
                  "%.0f%% of its prompt rate for %+.0f%% of its decode rate"
                  % ((c1 - c0) * box / (p0 - p1), (1 - p1 / p0) * 100, (c1 / c0 - 1) * 100))
        elif p0 <= p1:
            print("      prefill did not fall: the budget is not the constraint at this shape")
