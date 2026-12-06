#!/usr/bin/env python3
"""Where one engine boot's decode window actually goes, per token.

Reads `decode step timing` lines and reports the median per-step byte split, so a residency
loss can be priced in tok/s rather than argued about: the host-read bytes are the ones a
cache could not serve, and the step time is what they cost together.

usage: decodebytes.py <log> [...]        # one block per log
"""
import re
import sys

KEYS = {
    "step_ms": "step_ms", "dense": "dense_gb", "exp_dev": "exp_dev_gb",
    "exp_host": "exp_host_gb", "kv": "kv_gb", "kv_host": "kv_host_gb",
    "staged": "staged_gb", "link": "decode_link_gb_s", "mem": "decode_mem_gb_s",
}


def med(x):
    x = sorted(x)
    return x[len(x) // 2] if x else 0.0


def scan(path):
    acc = {k: [] for k in KEYS}
    for ln in open(path, errors="ignore"):
        if "decode step timing" not in ln:
            continue
        row = {}
        for name, pat in KEYS.items():
            m = re.search(pat + r"=([0-9.]+)", ln)
            if m:
                row[name] = float(m.group(1))
        if "step_ms" not in row:
            continue
        for name in acc:
            acc[name].append(row.get(name, 0.0))
    return acc


def main():
    for path in sys.argv[1:]:
        a = scan(path)
        n = len(a["step_ms"])
        if not n:
            print("%s: no decode steps logged" % path)
            continue
        m = {k: med(v) for k, v in a.items()}
        tot = m["dense"] + m["exp_dev"] + m["exp_host"] + m["kv"] + m["kv_host"] + m["staged"]
        host = m["exp_host"] + m["kv_host"]
        print("%s  decode steps=%d" % (path, n))
        print("  per token: total %.2f GB = dense %.2f + exp_dev %.2f + exp_host %.2f"
              " + kv %.3f + kv_host %.3f + staged %.2f"
              % (tot, m["dense"], m["exp_dev"], m["exp_host"], m["kv"], m["kv_host"], m["staged"]))
        print("  host-read share %.1f%% of bytes; step_ms %.1f -> tg %.1f; link %.1f GB/s;"
              " residency-only tg if host reads went free: %.1f"
              % (100 * host / tot if tot else 0, m["step_ms"], 1000 / m["step_ms"],
                 m["link"], 1000 / (m["step_ms"] * (1 - host / tot)) if m["step_ms"] else 0))


main()
