#!/usr/bin/env python3
"""Concurrent streams with HETEROGENEOUS content, per-stream attribution.

The reburst family shares one 123K corpus across streams, so it measures the
prefix-shared window. This one runs two (or more) disjoint corpora concurrently:
stream i takes CORPAS[i %% len(CORPAS)], every stream in flight at once (C = n),
and every line reports the per-stream prompt count and tg, so balance and the
per-content effect are visible, not just the aggregate.

usage: mixed2.py <window> <n-streams> <tag>
env:   LB_URL LB_API_KEY LB_MODEL LB_GEN AB_TIMEOUT
"""
import json, os, sys, threading, time, urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8090")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
GEN = int(os.environ.get("LB_GEN", "256"))
CORP = [
    ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
     "the ledger grows one careful paragraph at a time. "),
    ("Follow a cartographer mapping tidal shelves and forgotten anchors; "
     "the chart book grows one careful paragraph at a time. "),
    ("Trace an actuary rebuilding a century of storm ledgers one column at a "
     "time; the appendix never quite ends. "),
    ("Record a night-train conductor punching tickets through empty plains and "
     "sidings; the timetable runs long past dawn. "),
]

def post(i, W):
    n = max(1, (W - GEN) // 24)
    text = CORP[i % len(CORP)] * n + " Stream %d ordinal marker. " % i
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": GEN, "temperature": 0, "stream": False}
    hd = {"Content-Type": "application/json"}
    if KEY:
        hd["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(URL + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=hd)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=2400) as x:
            d = json.loads(x.read().decode())
    except Exception as e:
        return {"err": "%s %s" % (type(e).__name__, getattr(e, "code", "")),
                "span": round(time.time() - t0, 1)}
    u = d.get("usage") or {}
    ch = (d.get("choices") or [{}])[0]
    ct = u.get("completion_tokens", 0)
    return {"ptok": u.get("prompt_tokens", 0), "ctok": ct,
            "tg": round(ct / (time.time() - t0), 2), "fr": ch.get("finish_reason")}

def main():
    W = int(sys.argv[1]); N = int(sys.argv[2]); tag = sys.argv[3]
    out = {}
    def worker(i):
        out[i] = post(i, W)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
    t0 = time.time()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.time() - t0
    ok = [r for r in out.values() if r and not r.get("err")]
    tgs = sorted(r["tg"] for r in ok if r.get("tg"))
    rec = {"tag": tag, "win": W, "n": N, "wall": round(wall, 1),
           "agg": round(sum(r["ctok"] for r in ok) / wall, 1) if ok else None,
           "tg_all": [out[i].get("tg") for i in sorted(out)],
           "ptok_all": [out[i].get("ptok") for i in sorted(out)],
           "fr": [out[i].get("fr") for i in sorted(out)],
           "ratio": round(tgs[-1] / tgs[0], 2) if tgs and tgs[0] else None,
           "errs": N - len(ok)}
    print(json.dumps(rec), flush=True)
    with open("/data/work/legion/logs/mixed2-%s.jsonl" % tag, "a") as f:
        f.write(json.dumps(rec) + "\n")

main()
