"""从引擎日志抽逐请求账本：到达时刻、prompt/cached、queue、prefill 秒。
用法: python3 reqlog.py <LOG> [SINCE_ISO_SUBSTRING]
"""
import re, sys

pat = re.compile(r"^(\S+) .*request done prompt_tokens=(\d+) cached_tokens=(\d+) "
                 r"completion_tokens=(\d+) queue_ms=([0-9.]+) priority=\d+ "
                 r"seconds=([0-9.]+) prefill_seconds=([0-9.]+)")
log = sys.argv[1]
since = sys.argv[2] if len(sys.argv) > 2 else ""
rows = []
for line in open(log, errors="replace"):
    m = pat.match(line)
    if not m:
        continue
    ts, pt, ct, comp, q, sec, pf = m.groups()
    if since and ts < since:
        continue
    rows.append((ts[11:19], int(pt), int(ct), int(comp), float(q), float(sec), float(pf)))
tp = sum(r[1] for r in rows)
tc = sum(r[2] for r in rows)
print("n=%d  prompt=%d  cached=%d (%.1f%%)  computed=%d  sum_pf=%.1fs  sum_wall=%.1fs"
      % (len(rows), tp, tc, 100.0 * tc / max(tp, 1), tp - tc,
         sum(r[6] for r in rows), sum(r[5] for r in rows)))
print("%-9s %9s %9s %6s %8s %8s %8s  %s" % ("done", "prompt", "cached", "reuse%", "queue", "wall", "pf", "arrival"))
for ts, pt, ct, comp, q, sec, pf in rows:
    try:
        h, mi, s = ts.split(":")
        arr = "%s:%02d:%05.2f" % (h, int(mi), (int(s) - sec + 3600 * 0) % 60 + (60 if int(s) - sec < 0 else 0))
    except Exception:
        arr = "?"
    print("%-9s %9d %9d %5.1f%% %8.1f %8.1f %8.1f  %s"
          % (ts, pt, ct, 100.0 * ct / max(pt, 1), q, sec, pf, arr))
