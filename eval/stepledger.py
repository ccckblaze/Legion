#!/usr/bin/env python3
"""Legion's own window ledger: parse the engine's `step timing` lines into a per-step table.

`LEGION_DEBUG_STEP_TIMING=1` makes the engine log every step: the groups it ran, each group's
chunk, how many decode rows rode along, the wall, and the bytes it read. That is the same ledger
Strata's STRATA_DECODE_TIMING gives, and it answers the one question the aggregate rate cannot:
whether a decoding row advanced because the engine was fast, or because the step it was inside
took six seconds.

Classes, and why they matter:
  decode-only  nothing but rows decoding: every step is one token (or one verify pass) per row,
               so the step's wall IS the inter-token latency.
  mixed        a prompt chunk and decode rows in the same step: the rows advance once per step,
               so a prompt step of T seconds costs the rows T seconds each, whatever else happens.
  prefill-only a prompt step with no rows waiting: the cost is the expert bytes it stages.

usage: stepledger.py <log> [max_steps_printed]
"""
import re
import sys
from collections import defaultdict

PAT = re.compile(
    r"^(?P<ts>\S+) .*step timing step=(?P<step>\d+) groups=(?P<groups>\d+) "
    r"chunk_tokens=\[(?P<chunks>[^\]]*)\] decode_rows=(?P<rows>\d+) "
    r"verify=(?P<verify>\S+) step_ms=(?P<ms>[\d.]+)(?P<rest>.*)$"
)
NUM = re.compile(r"(\w+)=(-?[\d.]+)")


def main():
    if len(sys.argv) < 2:
        __doc__ and print(__doc__)
        return 2
    log = sys.argv[1]
    show = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    steps = []
    with open(log, "r", errors="replace") as fh:
        for line in fh:
            m = PAT.search(line)
            if not m:
                continue
            d = m.groupdict()
            d["step"] = int(d["step"])
            d["chunks"] = [int(x) for x in d["chunks"].replace(" ", "").split(",") if x]
            d["ms"] = float(d["ms"])
            d["rows"] = int(d["rows"])
            d["extra"] = {k: float(v) for k, v in NUM.findall(d["rest"])}
            steps.append(d)
    if not steps:
        print("no `step timing` lines in %s (start the lane with LEGION_DEBUG_STEP_TIMING=1)" % log)
        return 1

    total = sum(s["ms"] for s in steps) / 1000.0
    cls = defaultdict(lambda: {"n": 0, "s": 0.0, "tok": 0, "gb": 0.0})
    # The engine's sampling rule (src/engine/lm.rs): with LEGION_DEBUG_STEP_TIMING=1 every
    # multi-group step is logged, but a single-group one only every 64th
    # (`timing > 1 || groups_of_step > 1 || seen % 64 == 0`). An unweighted sum of the lines
    # therefore over-credits mixed steps; detect the rule from the logged step numbers and give
    # each line the weight its sampling implies. Boot an arm with 2 to remove the question.
    single = [s["step"] for s in steps if int(s["groups"]) == 1]
    sgaps = sorted(set(b - a for a, b in zip(single, single[1:]))) if len(single) > 1 else []
    sampled = bool(single) and all(i % 64 == 0 for i in single) and (
        not sgaps or min(sgaps) >= 64)
    print("sampling: single_group_step_numbers%%64=%s gaps=%s -> %s" % (
        sorted(set(i % 64 for i in single))[:4], sgaps[:4],
        "single-group lines are 1-of-64 samples (weight 64)" if sampled
        else "every step logged (weight 1)"))
    weight = lambda s: 64.0 if (sampled and int(s["groups"]) == 1) else 1.0

    def classify(s):
        big = max(s["chunks"]) if s["chunks"] else 0
        return ("prefill-only" if s["rows"] == 0 else
                "mixed" if big > 2 * max(s["rows"], 1) else "decode-only")

    cls_w = defaultdict(lambda: {"n": 0.0, "s": 0.0, "gb": 0.0, "tok": 0.0})
    for s in steps:
        kind = classify(s)
        big = max(s["chunks"]) if s["chunks"] else 0
        w = weight(s)
        c = cls_w[kind]
        c["n"] += w
        c["s"] += w * s["ms"] / 1000.0
        c["gb"] += w * s["extra"].get("model_gb", 0.0)
        c["tok"] += w * (s["rows"] if s["rows"] else big)
    total_w = sum(c["s"] for c in cls_w.values())

    for s in steps:
        kind = classify(s)
        big = max(s["chunks"]) if s["chunks"] else 0
        c = cls[kind]
        c["n"] += 1
        c["s"] += s["ms"] / 1000.0
        c["tok"] += s["rows"] if kind != "prefill-only" else big
        c["gb"] += s["extra"].get("model_gb", 0.0)

    print("\nweighted by the sampling rule (the honest wall-clock split)")
    print("%-13s %8s %9s %7s %10s %9s %10s" % (
        "class", "steps", "seconds", "share", "avg_step_s", "GB/step", "tok/s-lane"))
    for kind in ("decode-only", "mixed", "prefill-only"):
        c = cls_w.get(kind)
        if not c or not c["n"]:
            continue
        per = c["s"] / c["n"]
        print("%-13s %8.0f %9.1f %6.1f%% %10.3f %9.1f %10.2f" % (
            kind, c["n"], c["s"], 100.0 * c["s"] / max(total_w, 1e-9), per,
            c["gb"] / c["n"], 1.0 / max(per, 1e-9)))
    print("accounted wall = %.1f s (raw lines %.1f s)" % (total_w, total))

    print("\nraw lines: steps=%d wall=%.1f s  (%s)" % (len(steps), total, log))
    print("%-13s %5s %8s %7s %10s %9s %9s" % (
        "class", "n", "seconds", "share", "avg_step_s", "GB/step", "GB/s"))
    for kind in ("decode-only", "mixed", "prefill-only"):
        c = cls.get(kind)
        if not c or not c["n"]:
            continue
        print("%-13s %5d %8.1f %6.1f%% %10.2f %9.1f %9.1f" % (
            kind, c["n"], c["s"], 100.0 * c["s"] / total, c["s"] / c["n"],
            c["gb"] / c["n"], c["gb"] / max(c["s"], 1e-9)))

    # The inter-token latency a decode row actually sees, per class.
    print("\nwhat one decode row pays per token")
    print("%-13s %12s %12s" % ("class", "if 1 row", "rows seen"))
    for kind in ("decode-only", "mixed", "prefill-only"):
        c = cls.get(kind)
        if not c or not c["n"]:
            continue
        avg = c["s"] / c["n"]
        rows = [s["rows"] for s in steps if s["rows"]]
        print("%-13s %11.2f s %12s" % (
            kind, avg, ("%d max / %d med" % (max(rows), sorted(rows)[len(rows) // 2])) if rows else "-"))

    print("\nslowest %d steps" % show)
    for s in sorted(steps, key=lambda x: -x["ms"])[:show]:
        print("  step=%-6s %-8s rows=%-3d chunks=%-28s %7.0f ms  model_gb=%-8.1f mem_gb_s=%-6.1f" % (
            s["step"], "g" + s["groups"], s["rows"], str(s["chunks"])[:28], s["ms"],
            s["extra"].get("model_gb", 0.0), s["extra"].get("mem_gb_s", 0.0)))

    # Where the roofline sits: the engine reports the bytes and the rate of every step.
    rates = [s["extra"].get("mem_gb_s", 0.0) for s in steps if s["extra"].get("mem_gb_s")]
    if rates:
        rates.sort()
        print("\nlink rate GB/s: p10=%.1f med=%.1f p90=%.1f max=%.1f (n=%d)" % (
            rates[len(rates) // 10], rates[len(rates) // 2],
            rates[min(len(rates) - 1, 9 * len(rates) // 10)], rates[-1], len(rates)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
