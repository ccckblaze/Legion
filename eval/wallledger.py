#!/usr/bin/env python3.11
"""wallledger.py <log> [more logs] - read the engine's own decode-wall ledger out of a boot.

lm.rs:8655 logs one INFO line per ledger window and says so in the comment: the per-grant debug line
needs LEGION_DEBUG_STEP_TIMING, which no lane sets, so "both shares promoted so far were
unverifiable on live traffic, in either direction". This line is not: it carries how often the
let-way gate opened, how many rounds and how much wall it spent, the biggest budget it ever granted,
the biggest row count it granted at, and the three knobs it is running with.

What to read it for:
  grants per window   - is the gate firing at all on this traffic? (share=90 that never opens is a
                        flag we believe in but do not have)
  ms / window_s       - how much of the lane's wall the decode rounds took
  max_budget_ms       - the shape of the worst step: at share 90 this is 9x the step, so a 7 s storm
                        step grants 63 s.  Compare with LEGION_DECODE_WALL_CAP_MS (unset = no cap).
  rounds/grants       - rounds per opening: how many tokens a granted window actually produced.
"""
import re, sys

PAT = re.compile(r"window_s=(\d+) grants=(\d+) rounds=(\d+) ms=(\d+) max_budget_ms=(\d+) "
                 r"max_rows=(\d+) share=(\d+) min_rows=(\d+) cap_ms=(\d+) total_grants=(\d+) total_ms=(\d+)")


def main(paths):
    for path in paths:
        rows = []
        for line in open(path, errors="replace"):
            if "decode wall ledger" not in line:
                continue
            m = PAT.search(line)
            if not m:
                continue
            rows.append((line[11:19],) + tuple(int(x) for x in m.groups()))
        print("== %s: %d ledger windows ==" % (path, len(rows)))
        if not rows:
            continue
        print("  %8s %6s %6s %7s %8s %7s %10s %5s %5s %6s"
              % ("time", "win_s", "grants", "rounds", "wall_ms", "r/grant", "max_bud_ms",
                 "rows", "share", "cap_ms"))
        for r in rows[-30:]:
            print("  %8s %6d %6d %7d %8d %7.1f %10d %5d %5d %6d"
                  % (r[0], r[1], r[2], r[3], r[4], r[3] / max(r[2], 1),
                     r[5], r[6], r[7], r[9]))
        wsum = sum(r[1] for r in rows)
        g, rd, ms = sum(r[2] for r in rows), sum(r[3] for r in rows), sum(r[4] for r in rows)
        print("  totals over %d s of ledger windows: grants=%d rounds=%d wall_ms=%d (%.1f%% of the wall)"
              % (wsum, g, rd, ms, 100.0 * ms / max(wsum * 1000, 1)))
        print("  biggest grant: %d ms at %d rows; share seen %s; cap_ms seen %s"
              % (max(r[5] for r in rows), max(r[6] for r in rows),
                 sorted({r[7] for r in rows}), sorted({r[9] for r in rows})))


if __name__ == "__main__":
    main(sys.argv[1:])
