#!/usr/bin/env python3.11
"""The graduation bill: where the engine's wall went between "arrived" and "decoding" (S43.6/S67).

The storm's aggregate is not a windowing mystery in this shape: a stream decodes only after its
prompt is read, so

    aggregate_decode ~= (1 - cold_tokens_arriving_per_s / PP_rate) x N_streams x tg_single

with PP_rate the engine's own cold-prefill rate. This reads both sides out of the request log:
per request it takes prompt_tokens, cached_tokens, prefill_seconds, seconds and the completion
count, and bills the window as (a) prompt tokens that had to be computed cold, (b) the prefill
wall they took, (c) the decode wall left over, and (d) the overlap the engine actually achieved.

Prints only integers, labels and rates - never model text.

usage: gradbill.py LOG [--from ISO_UTC] [--to ISO_UTC]
"""
import re
import sys

def f(line, key, cast=float, default=0.0):
    m = re.search(r"\b%s=([^\s]+)" % key, line)
    if not m:
        return default
    try:
        return cast(m.group(1))
    except ValueError:
        return default


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    path = sys.argv[1]
    lo = sys.argv[sys.argv.index("--from") + 1] if "--from" in sys.argv else ""
    hi = sys.argv[sys.argv.index("--to") + 1] if "--to" in sys.argv else ""
    reqs = []
    for ln in open(path, errors="replace"):
        if "request done" not in ln:
            continue
        t = ln[:19]
        if (lo and t < lo) or (hi and t >= hi):
            continue
        p = f(ln, "prompt_tokens", int)
        c = f(ln, "cached_tokens", int)
        o = f(ln, "completion_tokens", int)
        if p <= 0:
            continue
        reqs.append({
            "t": t, "p": p, "c": c, "o": o,
            "sec": f(ln, "seconds"), "pf": f(ln, "prefill_seconds"),
            "q": f(ln, "queue_ms") / 1e3,
            "tg": f(ln, "decode_tok_s"),
        })
    if not reqs:
        print("no `request done` lines in that window")
        return 1
    cold = sum(r["p"] - r["c"] for r in reqs)
    cached = sum(r["c"] for r in reqs)
    pfw = sum(r["pf"] for r in reqs)
    dec = sum(r["o"] for r in reqs)
    dekw = sum(r["o"] / r["tg"] for r in reqs if r["tg"] > 0)
    wall = sum(r["sec"] + r["q"] for r in reqs)
    span0, span1 = reqs[0]["t"], reqs[-1]["t"]
    import datetime
    def ts(x):
        return datetime.datetime.fromisoformat(x).timestamp()
    try:
        elapsed = max(ts(span1) - ts(span0), 1.0)
    except ValueError:
        elapsed = max(wall, 1.0)
    print("window            %s .. %s   (%.0f s elapsed, %d requests)"
          % (span0, span1, elapsed, len(reqs)))
    print("prompt tokens     %d cold + %d cached" % (cold, cached))
    print("prefill wall      %.0f s summed -> %.0f cold tok/s per prefill-second"
          % (pfw, cold / pfw if pfw else 0))
    print("arrival rate      %.0f cold tok/s of the elapsed window -> the band keeps %.0f%% of it"
          % (cold / elapsed, 100.0 * (1.0 - min(cold / elapsed / (cold / pfw if pfw else 1), 1.0))))
    print("decode tokens     %d over %.0f s of stream-decode time -> aggregate %.1f tok/s"
          % (dec, dekw, dec / dekw if dekw else 0))
    print("decode share      %.1f%% of the elapsed window is a stream decoding (sum of lives)"
          % (100.0 * dekw / elapsed))
    print("queue             p50 %.1f s max %.1f s"
          % (sorted(r["q"] for r in reqs)[len(reqs) // 2], max(r["q"] for r in reqs)))
    print()
    print("the identity, per request: life = queue + prefill + decode")
    print("%-10s %9s %8s %8s %8s %7s %8s %9s" % (
        "prompt", "cold", "queue_s", "pf_s", "dec_s", "tok", "tg", "share%"))
    for r in sorted(reqs, key=lambda x: -x["sec"])[:18]:
        d = r["o"] / r["tg"] if r["tg"] > 0 else 0
        print("%-10d %9d %8.1f %8.1f %8.1f %7d %8.2f %9.1f" % (
            r["p"], r["p"] - r["c"], r["q"], r["pf"], d, r["o"], r["tg"],
            100.0 * d / r["sec"] if r["sec"] else 0))
    print()
    print("engine wall used  %.0f s prefill + %.0f s decode-attention = %.0f s against %.0f s elapsed"
          % (pfw, dekw, pfw + dekw, elapsed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
