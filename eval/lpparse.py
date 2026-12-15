#!/usr/bin/env python3
"""lpparse.py - summarize a lightprobe boot log: warm/cold row latency split."""
import re, sys
log = open(sys.argv[1], errors="ignore").read()
rows = re.findall(
    r"request done prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
    r" queue_ms=([\d.]+) priority=\d+ seconds=([\d.]+)", log)
cold = [r for r in rows if int(r[0]) > 50000]
warm = [r for r in rows if int(r[0]) <= 50000]


def med(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2.0


print("cold n=%d wall_med=%.1f queue_med=%.1f queue_max=%.1f" % (
    len(cold), med([float(r[4]) for r in cold]),
    med([float(r[3]) for r in cold]),
    max([float(r[3]) for r in cold], default=0.0)))
if warm:
    print("warm n=%d wall_med=%.1f wall_max=%.1f queue_med=%.1f queue_max=%.1f" % (
        len(warm), med([float(r[4]) for r in warm]),
        max(float(r[4]) for r in warm), med([float(r[3]) for r in warm]),
        max(float(r[3]) for r in warm)))
else:
    print("warm n=0")
print("light_admits=%d" % len(re.findall(r"light row admitted", log)))
m = re.findall(r"block_light=(\d+)", log)
print("block_light_last=%s max=%s" % (m[-1] if m else "-", max(map(int, m), default=0)))
print("oom_lines=%d" % len(re.findall(r"cudaMalloc failed", log)))
