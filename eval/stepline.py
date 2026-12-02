"""Mine `LEGION_DEBUG_STEP_TIMING` step lines: where a mixed step's wall actually goes.

`=2` logs every prompt-bearing step, which is what the mixed-window question needs: for each step,
the prompt tokens it carried, the decoding rows it carried, its wall, and the model bytes it moved.
Bucketing by "rows present or not" answers whether a prompt chunk costs the same when it shares the
step with decoding sequences, which is where the band's 4x gap lives.

usage: stepline.py <engine.log> [--from UNIX --to UNIX]
"""

import re
import statistics
import sys

LINE = re.compile(
    r"^(?P<ts>\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)\.\d+Z\s+INFO step timing .*?"
    r"chunk_tokens=\[(?P<chunks>[0-9, ]*)\] decode_rows=(?P<rows>\d+) verify=(?P<verify>\w+) "
    r"step_ms=(?P<ms>[\d.]+) model_gb=(?P<gb>[\d.]+) model_gb_s=(?P<gbs>[\d.]+) "
    r"mem_gb_s=(?P<mem>[\d.]+) roofline_pct=(?P<roof>[\d.]+) link_gb_s=(?P<link>[\d.]+)"
)


def epoch(ts):
    import calendar
    import time

    return calendar.timegm(time.strptime(ts, "%Y-%m-%dT%H:%M:%S"))


def main():
    path = sys.argv[1]
    lo = hi = None
    if "--from" in sys.argv:
        lo = int(sys.argv[sys.argv.index("--from") + 1])
        hi = int(sys.argv[sys.argv.index("--to") + 1])
    buckets = {}
    for line in open(path, errors="replace"):
        m = LINE.match(line)
        if not m:
            continue
        t = epoch(m.group("ts"))
        if lo and not (lo <= t <= hi):
            continue
        chunks = [int(x) for x in m.group("chunks").split(",") if x.strip()]
        prompt = sum(c for c in chunks if c > 1)
        rows = int(m.group("rows"))
        if m.group("verify") == "true":
            continue
        key = ("prompt" if prompt else "decodeonly", min(rows, 8))
        buckets.setdefault(key, []).append((prompt, rows, float(m.group("ms")),
                                            float(m.group("gb")), float(m.group("gbs")),
                                            float(m.group("link")), chunks))
    print("%-9s %5s %6s %8s %9s %9s %8s %8s" % (
        "kind", "rows", "n", "prompt", "step_ms", "GB/step", "GB/s", "ms/tok"))
    for key in sorted(buckets, key=lambda k: (k[0], k[1])):
        rs = buckets[key]
        p = statistics.median([x[0] for x in rs])
        ms = statistics.median([x[2] for x in rs])
        gb = statistics.median([x[3] for x in rs])
        gbs = statistics.median([x[4] for x in rs])
        rate = 1000.0 * p / ms if p else 0.0
        print("%-9s %5d %6d %8.0f %9.1f %9.2f %8.1f %8.3f" % (
            key[0], key[1], len(rs), p, ms, gb, gbs, rate))
        if key[0] == "prompt":
            shapes = {}
            for x in rs:
                shapes[tuple(x[6])] = shapes.get(tuple(x[6]), 0) + 1
            top = sorted(shapes.items(), key=lambda kv: -kv[1])[:4]
            print("           shapes:", ", ".join("%s x%d" % (list(s), n) for s, n in top))


main()
