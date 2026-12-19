#!/usr/bin/env python3.11
"""Prefill AND decode two-factor table for the alternating-order boots, from an explicit map.

`async4tab.py` reads the prefill half only, which is the right ruler for a prompt-side flag.  This
ticket moves the expert cache's learning currency, and the bill shows up on both sides: a deep
window's prompt steps should cost the same or less, and its generation should stream fewer weight
bytes per token.  So every cold deep request is read twice:

  prefill  tok/s     = prompt_tokens / prefill_seconds
           MB/token  = prefill_model_gb / prompt_tokens * 1e3   (bytes each token must stream)
           GB/s      = prefill_model_gb_s                        (achieved rate)
  decode   tok/s     = decode_tok_s (the engine's own, excludes prefill)
           MB/token  = decode_model_gb / completion_tokens * 1e3
           GB/s      = decode_model_gb_s
  rank                = the order the request finished within its boot: the position ladder is the
                        ticket's acceptance number (rank 3 and 4 pay the polluted cache).

Usage: tallytab.py <dir> arm=file[,file...] ...
"""
import glob
import os
import re
import statistics
import sys

FIELDS = ("pf_rate", "pf_mb", "pf_gbs", "tg", "dec_mb", "dec_gbs")


def rows(path):
    out = []
    with open(path, errors="replace") as f:
        for ln in f:
            if "request done" not in ln:
                continue
            d = dict(re.findall(r"(\w+)=([0-9.]+)", ln))
            pt = float(d.get("prompt_tokens", 0))
            ca = float(d.get("cached_tokens", 0))
            pf = float(d.get("prefill_seconds", 0))
            ct = float(d.get("completion_tokens", 0))
            pgb = float(d.get("prefill_model_gb", 0))
            pgbs = float(d.get("prefill_model_gb_s", 0))
            tg = float(d.get("decode_tok_s", 0))
            dgb = float(d.get("decode_model_gb", 0))
            dgbs = float(d.get("decode_model_gb_s", 0))
            if pt < 32768 or ca > 1024 or pf <= 0 or pgbs <= 0:
                continue
            r = [pt / pf, pgb / pt * 1e3, pgbs, tg, (dgb / ct * 1e3) if ct >= 8 else 0.0, dgbs]
            out.append((r, ct))
    return out


def main():
    base = sys.argv[1]
    arms = []
    for spec in sys.argv[2:]:
        name, _, files = spec.partition("=")
        paths = []
        for pat in files.split(","):
            paths += glob.glob(pat if os.path.isabs(pat) else os.path.join(base, pat))
        arms.append((name, sorted(paths)))

    data = {}
    rank = {}
    for name, paths in arms:
        per = []
        for p in paths:
            rs = rows(p)
            for k, (r, ct) in enumerate(rs, 1):
                per.append(r)
                rank.setdefault(name, {}).setdefault(k, []).append(r)
        if not per:
            print("  %-12s (no cold deep rows: %s)" % (name, ",".join(os.path.basename(p) for p in paths)))
            continue
        data[name] = [statistics.median(c) for c in zip(*per)]
        print("  %-12s n=%-3d pf %6.0f tok/s %7.2f MB/tok %5.1f GB/s | decode %6.2f tok/s %8.2f MB/tok %5.1f GB/s"
              % (name, len(per), data[name][0], data[name][1], data[name][2],
                 data[name][3], data[name][4], data[name][5]))

    names = list(data)
    if len(names) >= 2:
        b = data[names[0]]
        print("  vs %s (medians over the boot's cold deep requests)" % names[0])
        for a in names[1:]:
            m = data[a]
            d = lambda i: 100 * (m[i] - b[i]) / b[i] if b[i] else float("nan")
            print("  %-12s prefill %+.1f%% tok/s %+.1f%% MB/tok %+.1f%% GB/s | decode %+.1f%% tok/s "
                  "%+.1f%% MB/tok %+.1f%% GB/s" % (a, d(0), d(1), d(2), d(3), d(4), d(5)))

    if rank:
        print("  rank ladder (rank = finish order in the boot; n boots per arm in parentheses)")
        hdr = "  %-12s %5s %8s %9s %6s | %7s %9s" % ("arm", "rank", "pf tok/s", "pf MB/tok", "GB/s", "tg", "dec MB/tok")
        print(hdr)
        for name in names:
            for k in sorted(rank[name]):
                med = [statistics.median(c) for c in zip(*rank[name][k])]
                print("  %-12s %5d %8.0f %9.2f %6.1f | %7.2f %9.2f" % (
                    name, k, med[0], med[1], med[2], med[3], med[4]))
        if len(names) >= 2:
            print("  rank 3/4 decode MB/token, vs %s (the acceptance number)" % names[0])
            for name in names[1:]:
                for k in (3, 4):
                    r0, r1 = rank[names[0]].get(k), rank[name].get(k)
                    if not r0 or not r1:
                        continue
                    m0 = statistics.median([c[4] for c in r0])
                    m1 = statistics.median([c[4] for c in r1])
                    t0 = statistics.median([c[3] for c in r0])
                    t1 = statistics.median([c[3] for c in r1])
                    if m0 <= 0 or t0 <= 0:
                        # This harness answers its cold rows with one token, so the decode half of
                        # the bill lives in agg.jsonl; keep the prefill columns of the ladder.
                        print("    rank %d: pf %6.0f -> %6.0f tok/s | %7.2f -> %7.2f MB/token (n/a decode)"
                              % (k, statistics.median([c[0] for c in r0]),
                                 statistics.median([c[0] for c in r1]),
                                 statistics.median([c[1] for c in r0]),
                                 statistics.median([c[1] for c in r1])))
                        continue
                    print("    rank %d: %8.2f -> %8.2f MB/token (%+.1f%%) | tg %6.2f -> %6.2f (%+.1f%%)"
                          % (k, m0, m1, 100 * (m1 - m0) / m0, t0, t1, 100 * (t1 - t0) / t0))


main()
