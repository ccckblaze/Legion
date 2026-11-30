#!/usr/bin/env python3
"""Read a Legion boot log: the cold-prefill and deep-window decode accounting.

Pulls the engine's own per-request line (`request done ... prefill_seconds=...
prefill_link_gb_s=... decode_link_gb_s=...`) and splits it into cold prompts
(prompt >= --min-prompt, cached < 10% of it) and warm deep decode (cached >= 90%),
so an A/B arm reads as median prefill wall, the link rate it ran at, and the decode
rate the same window left behind.

usage: csread.py <logfile> [--min-prompt 100000]
"""
import json
import re
import statistics
import sys

PAT = re.compile(
    r"request done prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+).*?"
    r"seconds=([\d.]+) prefill_seconds=([\d.]+)(?: decode_tok_s=([\d.]+))?"
    r" prefill_model_gb=.*?prefill_link_gb_s=([\d.]+) decode_model_gb=.*?"
    r"decode_mem_roofline_pct=([\d.]+) decode_link_gb_s=([\d.]+)"
)


def main():
    log = sys.argv[1]
    minp = 100000
    if "--min-prompt" in sys.argv:
        minp = int(sys.argv[sys.argv.index("--min-prompt") + 1])
    cold, warm = [], []
    with open(log, "rb") as f:
        for raw in f:
            m = PAT.search(raw.decode("utf8", "replace"))
            if not m:
                continue
            p, c, _done, _secs, pf, dt, pl, roof, dl = m.groups()
            p, c = int(p), int(c)
            if p < minp:
                continue
            row = {"p": p, "c": c, "prefill_s": float(pf), "link": float(pl),
                   "decode_tok_s": float(dt or 0.0), "decode_link": float(dl),
                   "decode_roofline": float(roof)}
            (warm if c >= 0.9 * p else cold).append(row)
    med = (lambda rows, k: round(statistics.median([r[k] for r in rows]), 3) if rows else None)
    print(json.dumps({
        "cold_n": len(cold), "cold_prefill_s_med": med(cold, "prefill_s"),
        "cold_link_med": med(cold, "link"), "cold_tok_s_med": (
            round(statistics.median([r["p"] / r["prefill_s"] for r in cold]), 1) if cold else None),
        "cold_decode_med": med(cold, "decode_tok_s"), "cold_decode_link": med(cold, "decode_link"),
        "cold_roofline_med": med(cold, "decode_roofline"),
        "warm_n": len(warm), "warm_decode_med": med(warm, "decode_tok_s"),
        "warm_decode_link": med(warm, "decode_link"),
        "warm_prefill_s_med": med(warm, "prefill_s"), "warm_link_med": med(warm, "link")},
    ))


if __name__ == "__main__":
    main()
