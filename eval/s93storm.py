#!/usr/bin/env python3
"""s93storm.py - one cold storm plus the warm-stream interference readout (docs 59.23 queue).

The shape production actually sees: six brand-new deep sessions arrive together (an agent
fork wave), and the sessions already warm keep asking questions while the storm prefills.
coldstorm.py measures the storm itself; what no fixture measured is the *collateral*: the
tg and the client-visible latency of a warm probe stream during the storm and right after it.

One call = one storm. Timeline:
  warm baseline  - two rounds of 8K probes (the first round builds the tier entries, the
                   second is the "quiet before the storm" number for the same prompt);
  storm          - N x WIN cold streams fired, probes fired one at a time every
                   S93_PROBE_EVERY seconds until the storm joins;
  recovery       - three more probe rounds right after the last storm stream returns.
Reports per probe: tg (the engine's own predicted_per_second), span (client wall, queue
included). The engine log carries queue_ms per request; band it with logband.py.

env: CS_SEED (storm corpora), LB_URL/LB_API_KEY/LB_MODEL (read by coldstorm),
     S93_N (6) S93_GEN (400) S93_PROBE_KTOK (8) S93_PROBE_GEN (96) S93_PROBE_EVERY (20)
     S93_PROBE_STREAMS (2)
"""
import json
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coldstorm  # noqa: E402


def fire_probe(streams, res):
    """One round of warm probes, sequential; each slot keeps its own corpus."""
    for i in streams:
        # coldstorm.post writes res[stream_id] - the slot table must cover the id, not one cell.
        r = [None] * (i + 1)
        coldstorm.post(i, int(os.environ.get("S93_PROBE_KTOK", "8")) * 1000,
                       int(os.environ.get("S93_PROBE_GEN", "96")), r)
        d = r[0] or {"tg": 0.0, "span": 0.0, "ptok": 0, "err": "nobody"}
        res[i] = {"tg": round(d.get("tg") or 0.0, 2), "span": d.get("span"),
                  "ptok": d.get("ptok"), "err": d.get("err")}
    return [res[i] for i in streams]


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "s93"
    win = int(sys.argv[2]) if len(sys.argv) > 2 else 262144
    n = int(os.environ.get("S93_N", "6"))
    gen = int(os.environ.get("S93_GEN", "400"))
    every = int(os.environ.get("S93_PROBE_EVERY", "20"))
    streams = [100 + k for k in range(int(os.environ.get("S93_PROBE_STREAMS", "2")))]

    base = [None] * (max(streams) + 1)
    for _ in range(2):
        last = fire_probe(streams, base)

    res = [None] * n
    ths = [threading.Thread(target=coldstorm.post, args=(i, win, gen, res)) for i in range(n)]
    t0 = time.time()
    for t in ths:
        t.start()
    during = []
    while any(t.is_alive() for t in ths):
        for t in ths:
            t.join(timeout=max(0.2, every * (len(during) + 1) - (time.time() - t0)))
        if any(t.is_alive() for t in ths) and time.time() - t0 > every * (len(during) + 1):
            p = [None] * (max(streams) + 1)
            during.append({"t": round(time.time() - t0, 1), "probes": fire_probe(streams, p)})
    wall = round(time.time() - t0, 1)

    ok = [r for r in res if r and not r["err"]]
    tgs = sorted(round(r["tg"], 2) for r in ok)
    storm = {
        "wall": wall,
        "agg": round(sum(r["ctok"] or 0 for r in ok) / wall, 1) if wall else 0.0,
        "tg_all": tgs,
        "ptok_all": [r["ptok"] for r in ok],
        "errs": n - len(ok),
    }
    after = []
    for _ in range(3):
        p = [None] * (max(streams) + 1)
        after.append({"t": round(time.time() - t0, 1), "probes": fire_probe(streams, p)})

    print(json.dumps({"tag": tag, "win": win, "n": n, "seed": coldstorm.SEED,
                      "storm": storm, "baseline": last, "during": during, "after": after},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
