#!/usr/bin/env python3
"""Read decode rate where it is steady, not where the boot's refill window says it is.

`pparm.sh` measures its C1 immediately after the cold pass. A deep window that has just been read
in is also the window the expert cache is still refilling (15-20 s after a full-window revival,
50.13c), so the first decode sample lands in the worst part of the curve: pSF printed 28.53 and the
same boot, seven rounds later, printed 33.3-33.9. One number off that first sample would have priced
a 2.8x prefill win as an 8% decode loss. This replays the same prompt N times and reports every
round, so the shape of the ramp is in the record and the adopted figure is the settled one.

usage: tgsteady.py [reps]  env: TG_URL TG_KEY TG_MODEL TG_WIN TG_TOKENS TG_GAP CS_SEED CS_IGNORE_EOS
"""
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coldstorm as cs  # reuse its corpus, its headroom rule and its depth calibration verbatim

URL = os.environ.get("TG_URL", "http://127.0.0.1:8099/v1/chat/completions")
KEY = os.environ.get("TG_KEY", "")
MODEL = os.environ.get("TG_MODEL", "qwen3.8-flash-next-test")
WIN = int(os.environ.get("TG_WIN", "262144"))
GEN = int(os.environ.get("TG_TOKENS", "200"))
GAP = float(os.environ.get("TG_GAP", "15"))
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 6


def main():
    cs.URL = URL + ("" if URL.endswith("/chat/completions") else "/v1/chat/completions")
    cs.KEY = KEY
    cs.MODEL = MODEL
    os.environ.setdefault("CS_IGNORE_EOS", "1")  # a rate probe must hold to GEN on every round
    rows = []
    for r in range(REPS):
        # One stream slot, the same corpus every round: the first round reads the window in (and pays
        # for it), the rest hit it warm, so the sequence is the refill ramp itself. `post` returns a
        # dict already, and it calibrates the depth against the engine's own refusal, so this cannot
        # silently measure a shallower window than the arm claimed.
        res = {}
        cs.post(0, WIN, GEN, res)
        r0 = res.get(0) or {}
        if r0.get("err"):
            print(json.dumps({"rep": r, "err": r0["err"][:200]}), flush=True)
            return 1
        row = {"rep": r, "ptok": r0["ptok"], "ctok": r0["ctok"], "tg": round(r0["tg"], 2),
               "wall": r0["span"]}
        rows.append(row)
        print(json.dumps(row), flush=True)
        if r != REPS - 1:
            time.sleep(GAP)
    tgs = [x["tg"] for x in rows if x["tg"] > 0]
    if tgs:
        half = tgs[len(tgs) // 2:] if len(tgs) >= 4 else tgs[-1:]
        print(json.dumps({"summary": True, "first": tgs[0], "settled_median": round(statistics.median(half), 2),
                          "all": tgs, "settled_over_first": round(statistics.median(half) / tgs[0], 3)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
