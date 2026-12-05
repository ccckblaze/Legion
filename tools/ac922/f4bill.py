#!/usr/bin/env python3.11
"""Bill one F4 boot: the warm-turn queue floor, the prefill step that predicts it, the decode rows.

Three numbers, read from one engine log, in the form S66.3 stated the question:

  warm queue_ms    `request done` rows where cached_tokens >= 0.9 * prompt_tokens. S66.3's production
                   boot put 81 % of these between 6 and 10 s with p50 7.29 s. `floor` here is the
                   share below 3 s: the production boot had 0.0 %, so any arm that lifts that share
                   moved something real.
  prefill step_ms  `step timing` rows with decode_rows=0, binned by the chunk it processed. A step is
                   what an admission decision has to wait out, so its p50 is the floor's predicted
                   size; bytes/token = all-expert bytes x layers / micro sets it (S66.4).
  decode rows      `decode step timing` rows: how many streams shared a window, and the per-row tg
                   that implies (1000 / step_ms), plus the aggregate (rows x 1000 / step_ms).

  tools/ac922/f4bill.py <log> [more logs...]
"""
import re
import sys

WARM = 0.9
BINS = [(1, 1024), (1025, 4096), (4097, 8192), (8193, 12288), (12289, 1 << 30)]


def pct(vals, p):
    if not vals:
        return float("nan")
    v = sorted(vals)
    i = min(len(v) - 1, int(round((p / 100.0) * (len(v) - 1))))
    return v[i]


def field(line, name):
    m = re.search(r"\b%s=([0-9.]+)" % name, line)
    return float(m.group(1)) if m else None


def bill(path):
    warm, cold = [], []
    steps = {b: [] for b in BINS}
    rows_hist, per_row, aggr = {}, [], []
    drows = []
    with open(path, errors="ignore") as fh:
        for line in fh:
            if "request done" in line:
                pt = field(line, "prompt_tokens") or 0
                ct = field(line, "cached_tokens") or 0
                q = field(line, "queue_ms")
                if q is None or pt <= 0:
                    continue
                (warm if ct >= WARM * pt else cold).append(q)
            elif "step timing" in line and "decode step" not in line:
                if (field(line, "decode_rows") or 0) != 0:
                    continue
                m = re.search(r"chunk_tokens=\[(\d+)", line)
                sm = field(line, "step_ms")
                if not m or sm is None:
                    continue
                ch = int(m.group(1))
                for b in BINS:
                    if b[0] <= ch <= b[1]:
                        steps[b].append(sm)
                        break
            elif "decode step timing" in line:
                r = field(line, "rows") or 0
                sm = field(line, "step_ms")
                if sm is None or r <= 0:
                    continue
                rows_hist[int(r)] = rows_hist.get(int(r), 0) + 1
                per_row.append(1000.0 / sm)
                aggr.append(r * 1000.0 / sm)
                drows.append(int(r))

    print("== %s" % path)
    for tag, vals in (("warm", warm), ("cold", cold)):
        if not vals:
            print("  %s queue_ms: n=0" % tag)
            continue
        under = 100.0 * sum(1 for v in vals if v < 3000) / len(vals)
        print("  %s queue_ms n=%-4d p50=%8.0f p90=%8.0f max=%8.0f  <3s=%5.1f %%"
              % (tag, len(vals), pct(vals, 50), pct(vals, 90), max(vals), under))
    print("  prefill step_ms by chunk:")
    for b in BINS:
        v = steps[b]
        if v:
            print("    %6d-%-6d n=%-4d p50=%9.1f ms  p90=%9.1f" % (b[0], b[1], len(v), pct(v, 50), pct(v, 90)))
    if drows:
        hist = " ".join("%d:%d" % (k, rows_hist[k]) for k in sorted(rows_hist))
        print("  decode steps n=%d  rows{ %s }  per-row tg med=%.1f  aggregate tg med=%.1f max=%.1f"
              % (len(drows), hist, pct(per_row, 50), pct(aggr, 50), max(aggr)))
        print("  streams decoding at once: mean=%.2f" % (sum(drows) / float(len(drows))))
    else:
        print("  decode steps n=0")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    for p in sys.argv[1:]:
        bill(p)
        print()
