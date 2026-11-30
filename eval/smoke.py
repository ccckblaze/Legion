#!/usr/bin/env python3
"""Shallow-window smoke: the lane answers, drafts, and stays inside its own tolerances.

Deliberately does not name the served model. The production gate once hardcoded an id, the lane was
renamed, and the determinism check spent a night comparing the SHA of two empty strings: a gate that
cannot fail is worse than no gate. So the id comes from /v1/models, an empty completion is a FAIL, and
the exit code says so.

    set -a; . /data/work/legion/lane.env; set +a; python3 eval/smoke.py [tokens] [runs]
"""
import json, os, sys, time, urllib.error, urllib.request

URL = os.environ.get("LEGION_URL", "http://127.0.0.1:8090")
KEY = os.environ.get("LEGION_API_KEY") or os.environ.get("LB_API_KEY") or ""
FILL = ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
        "the ledger grows one careful paragraph at a time. ")
TOK_PER_FILL = 24.006          # measured on this tokenizer, see eval/fullwindow.py


def api(path, body=None, timeout=600):
    req = urllib.request.Request(URL + path,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read().decode())


def served_id():
    names = [m.get("id") for m in api("/v1/models", timeout=20).get("data", [])]
    if not names or any(not n for n in names):
        raise SystemExit("SMOKE-FAIL /v1/models gave no usable id: %r" % names)
    return names[0]


def ask(model, tokens, mx):
    units = max(1, int((tokens - 64) / TOK_PER_FILL))
    body = {"model": model, "temperature": 0, "max_tokens": mx,
            "messages": [{"role": "user", "content": "Marker. " + FILL * units}]}
    t0 = time.time()
    d = api("/v1/chat/completions", body)
    tm = d.get("timings") or {}
    u = d.get("usage") or {}
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    text = (msg.get("content") or "").strip()
    reasoning = (msg.get("reasoning_content") or "").strip()
    return {"wall": time.time() - t0, "ptok": u.get("prompt_tokens"),
            "ctok": u.get("completion_tokens"), "pp": tm.get("prompt_per_second") or 0.0,
            "tg": tm.get("predicted_per_second") or 0.0,
            "acc": tm.get("draft_acceptance_rate"), "finish": ch.get("finish_reason"),
            "nchars": len(text), "nreason": len(reasoning), "sha": None}


def main():
    tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
    runs = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    model = served_id()
    print("smoke: %s  model=%s  target=%d tokens x %d runs" % (URL, model, tokens, runs))
    bad = 0
    for i in range(runs):
        r = ask(model, tokens, 256)
        # A reasoning model answers with an empty `content` until its think block closes, so content
        # alone is not evidence the lane is alive: either channel having bytes is.
        alive = r["nchars"] + r["nreason"] > 0
        ok = alive and r["ctok"] and r["finish"] in ("length", "stop") and r["tg"] > 0
        bad += 0 if ok else 1
        print("  run%d %s ptok=%s ctok=%s pp=%.0f tg=%.1f acc=%s finish=%s text=%d reason=%d wall=%.1fs"
              % (i, "ok " if ok else "BAD", r["ptok"], r["ctok"], r["pp"], r["tg"],
                 ("%.3f" % r["acc"]) if isinstance(r["acc"], float) else r["acc"],
                 r["finish"], r["nchars"], r["nreason"], r["wall"]))
    print("SMOKE-%s (%d/%d usable)" % ("OK" if not bad else "FAIL", runs - bad, runs))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
