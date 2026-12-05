#!/usr/bin/env python3.11
"""The engine's own per-step phase bills, lined up with the steps they explain (AC922 #467).

A step's wall is in `step timing` (LEGION_DEBUG_STEP_TIMING); WHERE that wall goes is in three
lines the engine already knows how to write, all of them log-only:

  host time per step      DEBUG legion::engine::lm::host_time      microseconds per step, by
                                                                  host phase, over a 5 s window
  step front us           DEBUG legion::model::core::exec::step_front   one step: the laps from
                                                                  the last pass's picks to the
                                                                  first stage's launch
  stage graphs (...)      INFO  --stage-graph-stats                captures/builds/runs per 10 s

Boot with both DEBUG targets plus LEGION_DEBUG_STEP_TIMING=2 and this says whether a step's
fixed cost is host bookkeeping (a lap name), graph building (build_ms per run), or the device
(Exec with nothing else filled in).

Usage: stepphase.py LOG [--storm ISO_START ISO_END] [--front] [--windows]
"""
import re
import sys
import bisect

PHASES = ["loop", "plan", "pack", "exec", "sample", "device", "finish"]


def fields(line):
    return dict(re.findall(r"(\w+)=(\"[^\"]*\"|[^\s]+)", line))


def num(d, key, default=None):
    v = d.get(key)
    if v is None:
        return default
    v = v.strip('"')
    try:
        return float(v)
    except ValueError:
        return default


def stamp(line):
    return line[:23]


def main():
    args = [a for a in sys.argv[1:]]
    if not args:
        print(__doc__)
        return 2
    path = args[0]
    show_windows = "--windows" in args
    show_front = "--front" in args
    storm = None
    if "--storm" in args:
        i = args.index("--storm")
        storm = (args[i + 1], args[i + 2])

    steps = []      # (stamp, step_ms, tokens, decode_rows, groups)
    clocks = []     # (stamp, steps, host_us, {phase: us})
    fronts = []     # (stamp, [(lap, us)], pass_tail, between)
    graphs = []     # (stamp, seconds, runs, captures, capture_ms, build_ms, build_ahead_ms, why...)
    for line in open(path, errors="replace"):
        if "step timing" in line:
            d = fields(line)
            m = re.search(r"chunk_tokens=\[([^\]]*)\]", line)
            toks = sum(int(x) for x in re.findall(r"\d+", m.group(1))) if m else 0
            steps.append((stamp(line), num(d, "step_ms", 0.0), toks,
                          int(num(d, "decode_rows", 0) or 0), int(num(d, "groups", 0) or 0)))
        elif "host time per step" in line:
            d = fields(line)
            clocks.append((stamp(line), num(d, "steps", 0), num(d, "host_us", 0.0),
                           {p: num(d, p + "_us", 0.0) for p in PHASES},
                           num(d, "seqs_per_step", 0.0)))
        elif "step front us" in line:
            d = fields(line)
            laps = re.findall(r"\(\"(\w+)\",\s*(\d+)\)", line)
            fronts.append((stamp(line), [(n, int(v)) for n, v in laps],
                           num(d, "pass_tail", 0.0), num(d, "between", 0.0)))
        elif "stage graphs (" in line:
            d = fields(line)
            graphs.append((stamp(line), num(d, "seconds", 10.0), num(d, "runs", 0),
                           num(d, "captures", 0), num(d, "capture_ms", 0.0),
                           num(d, "build_ms", 0.0), num(d, "build_ahead_ms", 0.0),
                           num(d, "kept_graphs_built", 0), num(d, "captures_lost", 0),
                           num(d, "captures_changed", 0), num(d, "captures_reused", 0),
                           num(d, "sets_captured_ahead", 0)))

    def in_storm(t):
        return storm is None or (storm[0] <= t < storm[1])

    steps_f = [s for s in steps if in_storm(s[0])]
    clocks_f = [c for c in clocks if in_storm(c[0])]
    graphs_f = [g for g in graphs if in_storm(g[0])]
    fronts_f = [f for f in fronts if in_storm(f[0])]

    if not clocks_f and not steps_f:
        print("no `step timing` / `host time per step` lines in %s" % path)
        print("(needs RUST_LOG with legion::engine::lm::host_time=debug and "
              "LEGION_DEBUG_STEP_TIMING>=2)")
        return 1

    print("%s: %d step lines, %d host-clock windows, %d graph windows, %d step-front lines"
          % (path.rsplit("/", 1)[-1], len(steps_f), len(clocks_f), len(graphs_f), len(fronts_f)))

    # A step's own bill: tokens and riders, bucketed.
    print("\nstep timing (the wall):")
    buckets = {}
    for _, ms, toks, rows, groups in steps_f:
        buckets.setdefault((toks, rows > 0), []).append(ms)
    print("  %10s %6s %7s %10s %10s" % ("tokens", "riders", "n", "ms/step", "tok/s"))
    for key in sorted(buckets, key=lambda k: (k[0], k[1]))[:24]:
        toks, riders = key
        v = buckets[key]
        v.sort()
        print("  %10d %6s %7d %10.0f %10.0f" % (toks, "yes" if riders else "no", len(v),
                                                v[len(v) // 2], 1e3 * len(v) * toks / sum(v)))

    # The host clock: microseconds per step by phase, windowed.
    print("\nhost time per step (us/step; the wall of a step is the sum of these):")
    print("  %24s %6s %8s %8s" % ("window end", "steps", "host", "seqs")
          + "".join("%9s" % p for p in PHASES) + "%9s" % "sum")
    for t, n, host, us, seqs in (clocks_f if show_windows else clocks_f[-12:]):
        total = sum(us.values())
        print("  %24s %6.0f %8.0f %8.2f" % (t, n, host, seqs)
              + "".join("%9.0f" % us[p] for p in PHASES) + "%9.0f" % total)
    if clocks_f:
        n = sum(c[1] for c in clocks_f)
        w = sum(c[1] for c in clocks_f) or 1
        print("  %24s %6d %8.0f %8s" % ("MEAN OVER ALL", n,
                                        sum(c[1] * c[2] for c in clocks_f) / w, "-")
              + "".join("%9.0f" % (sum(c[1] * c[3][p] for c in clocks_f) / w) for p in PHASES))

    # The graph bill: is the constant a capture?
    if graphs_f:
        runs = sum(g[2] for g in graphs_f) or 1
        print("\nstage graphs (--stage-graph-stats), over %d windows:" % len(graphs_f))
        print("  runs %d  captures %d (%.2f/run)  capture_ms total %.0f (%.0f us/run)"
              % (sum(g[2] for g in graphs_f), sum(g[3] for g in graphs_f),
                 sum(g[3] for g in graphs_f) / runs, sum(g[4] for g in graphs_f),
                 1e3 * sum(g[4] for g in graphs_f) / runs))
        print("  build_ms %.0f (%.0f us/run)  build_ahead_ms %.0f  kept built %d  lost %d  "
              "changed %d  reused %d  precapture %d"
              % (sum(g[5] for g in graphs_f), 1e3 * sum(g[5] for g in graphs_f) / runs,
                 sum(g[6] for g in graphs_f), sum(g[7] for g in graphs_f),
                 sum(g[8] for g in graphs_f), sum(g[9] for g in graphs_f),
                 sum(g[10] for g in graphs_f), sum(g[11] for g in graphs_f)))

    # One step's front, by lap name.
    if fronts_f and show_front:
        names = []
        for _, laps, _, _ in fronts_f:
            for n, _v in laps:
                if n not in names:
                    names.append(n)
        print("\nstep front laps (us, median over %d steps):" % len(fronts_f))
        for n in names:
            v = sorted(us for _, laps, _, _ in fronts_f for nm, us in laps if nm == n)
            print("  %14s n=%5d med=%8.0f p90=%8.0f" % (n, len(v), v[len(v) // 2],
                                                        v[int(0.9 * (len(v) - 1))]))
    elif fronts_f:
        print("  (%d step-front lines: rerun with --front for the laps)" % len(fronts_f))
    return 0


if __name__ == "__main__":
    sys.exit(main())
