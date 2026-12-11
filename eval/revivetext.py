"""AC922 S84 §59: the revive gate - does a session read back what it wrote?

A cold-tier block has to restore everything a decode step reads. #1378 moved the sparse
indexer's pool keys into their own cache and the tier had no branch for them, so a revived
session scored its own history with stale bytes: fast, and answering a different question.
This tool tests the claim instead of the counters:

    phase cold    one full-window prompt, greedy `gen` tokens, hash the answer (writes the tier)
    (restart the lane: VRAM and the host mirror go, the disk tier stays)
    phase revive  the same bytes, hydrated from disk, hash the answer again

`REVIVE-TEXT-PASS` only when the hashes agree. It prints integers and a digest only - never
model text, never the fixture - because the corpus is a stand-in for a user's conversation.
Shares the byte-exact payload and its calibration cache with eval/fullwindow.py, so the blobs
under test are the ones the full-window arms already wrote.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fullwindow as fw  # noqa: E402

TOTAL = int(os.environ.get("RV_TOTAL", "262144"))
GEN_NOMINAL = int(os.environ.get("RV_GEN", "512"))
PREFIX = os.environ.get("RV_PREFIX", "Stream 0 of 4 marker. ")


def payload():
    """The cached byte-exact fixture, or the engine's answer to "what fits" if there is none."""
    ck = "%d|%s" % (TOTAL - GEN_NOMINAL, PREFIX)
    e = fw.CAL_CACHE.get(ck)
    if e and e.get("text") and e.get("ptok"):
        return e["text"], int(e["ptok"]), TOTAL - int(e["ptok"])
    text, r = fw.exact(TOTAL - GEN_NOMINAL, PREFIX, 1)
    if text is None or not r.get("ptok"):
        raise SystemExit("RV-CALIB-FAILED finish=%s ptok=%s" % (r.get("finish"), r.get("ptok")))
    fw.CAL_CACHE[ck] = {"ptok": r["ptok"], "text": text}
    fw.CAL_DIRTY = True
    fw.cal_save()
    return text, int(r["ptok"]), TOTAL - int(r["ptok"])


def ask(text, gen):
    """Greedy continuation, with the engine's own accounting and a digest of the answer."""
    body = {"model": fw.MODEL, "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": gen, "stream": False}
    hd = {"Content-Type": "application/json"}
    if fw.KEY:
        hd["Authorization"] = "Bearer " + fw.KEY
    req = urllib.request.Request(fw.URL + "/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers=hd)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=fw.TMO) as x:
        d = json.loads(x.read().decode())
    u = d.get("usage") or {}
    tm = d.get("timings") or {}
    det = u.get("prompt_tokens_details") or {}
    ch = (d.get("choices") or [{}])[0]
    out = (ch.get("message") or {}).get("content") or ""
    return {
        "ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"),
        "cached": det.get("cached_tokens"), "finish": ch.get("finish_reason"),
        "ttft": round(((tm.get("queue_ms") or 0) + (tm.get("prompt_ms") or 0)) / 1000.0, 2),
        "tg": round(tm.get("predicted_per_second") or 0.0, 2),
        "pp": round(tm.get("prompt_per_second") or 0.0, 1),
        "wall": round(time.time() - t0, 2),
        "sha": hashlib.sha256(out.encode()).hexdigest()[:16],
        "chars": len(out),
    }


def main():
    phase = sys.argv[1] if len(sys.argv) > 1 else "cold"
    fw.cal_load()
    text, ptok, gen = payload()
    r = ask(text, gen)
    print("REVIVE-PHASE %s ptok=%s asked=%s gen=%d cached=%s finish=%s ttft=%s tg=%s pp=%s wall=%s sha=%s chars=%s"
          % (phase, ptok, GEN_NOMINAL, r["ctok"] or 0, r["cached"], r["finish"], r["ttft"],
             r["tg"], r["pp"], r["wall"], r["sha"], r["chars"]), flush=True)
    with open(os.environ.get("RV_OUT", "/data/work/legion/f6/revive-%s.json" % phase), "w") as f:
        json.dump(dict(phase=phase, target=ptok, gen=gen, **r), f, sort_keys=True)
    if phase != "cold":
        try:
            c = json.load(open(os.environ.get("RV_COLD", "/data/work/legion/f6/revive-cold.json")))
        except Exception as e:
            print("REVIVE-TEXT-NOREF %s" % type(e).__name__)
            raise SystemExit(2)
        same = c.get("sha") == r["sha"] and (c.get("ctok") or 0) == (r["ctok"] or 0)
        print("REVIVE-TEXT-%s cold=%s revive=%s ctok=%s/%s ttft=%s->%s"
              % ("PASS" if same else "FAIL", c.get("sha"), r["sha"], c.get("ctok"), r["ctok"],
                 c.get("ttft"), r["ttft"]), flush=True)
        raise SystemExit(0 if same else 1)


main()
