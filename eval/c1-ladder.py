#!/usr/bin/env python3
# C1 (AC922): the revive state-cache ladder, one boot at a time.
#
# C1 only answers a read this boot already verified, so the fixture has to produce *repeat*
# revives of the same (chain, key) inside a single boot. Two shapes do that for free:
#
#   - det3's 6 queries x 3 runs: run 1 ends a sequence, which dumps its state sidecar; runs 2 and
#     3 resume the same anchor chain, so each is one read-and-verify of the same content-addressed
#     bytes - 12 verify-reads per boot, 6 of them hits when the budget is on.
#   - a ~10K-token session: one 8192 resume boundary, so every follow-up turn, which adds only
#     tens of tokens, names the same sidecar. That is the agent shape the ticket is about.
#
# OFF and ON run on the same tier directory and the same lane shape, so the on-disk bytes are
# identical and only --conv-state-cache-mib differs.
#
# python3.6 on the box: no f-strings, no subprocess capture_output.
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

PORT = int(os.environ.get("C1_PORT", "8097"))
URL = "http://127.0.0.1:%d" % PORT
KEY = os.environ["LEGION_API_KEY"]
TAG = os.environ.get("C1_TAG", "arm")
LANE = os.environ.get("C1_LANE", "/data/work/legion/lane-c1-off.env")
MODEL = os.environ.get("C1_MODEL", "qwen3.8-flash-next")
OUT_PATH = os.environ.get("C1_OUT", "/data/work/legion/c1-%s.jsonl" % TAG)
DONE = "/data/work/legion/c1-%s.done" % TAG

QS = [
    "What is 27 times 43? Reply with just the number.",
    "A train covers 96 km in 48 minutes. What is its speed in km/h? Reply with just the number.",
    "The Arkwright contract was signed in 1873 by Elias Thorn. In what year was the "
    "contract signed? Reply with just the year.",
    "How many whole hours are in 500 minutes? Reply with just the number.",
    "Explain quickly: why do pipes sometimes sing when water runs? Two short sentences.",
    "Reply with exactly: LOCUS-9",
]

out = open(OUT_PATH, "w")


def log(step, **kw):
    kw["step"] = step
    kw["t"] = time.strftime("%H:%M:%S")
    out.write(json.dumps(kw) + "\n")
    out.flush()
    print(step, json.dumps(kw), flush=True)


def get(path):
    req = urllib.request.Request(URL + path, headers={"Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=30) as x:
        return json.loads(x.read().decode())


def ready():
    for _ in range(400):
        try:
            if get("/health").get("status") == "ok":
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


def ask(text, mt=48):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": text}],
                       "temperature": 0, "max_tokens": mt}).encode()
    req = urllib.request.Request(URL + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(req, timeout=3600).read().decode())
    return time.time() - t0, d


def answer(d):
    """The text the model actually said. A reasoning-mode spend empties `content` and leaves the
    answer in `reasoning_content`; hashing the empty string would make the bitwise gate green on
    sha256(""), which is exactly the false green the quality gate warns about."""
    m = (d.get("choices") or [{}])[0].get("message") or {}
    txt = m.get("content") or ""
    if not txt.strip():
        txt = m.get("reasoning_content") or ""
    if not txt.strip():
        raise SystemExit("C1-LADDER: empty completion, a sha over nothing proves nothing")
    return txt


def restart():
    env = dict(os.environ)
    env["RUST_LOG"] = "legion=debug"
    env["LEGION_LANE_ENV"] = LANE
    for k in ("LEGION_EXTRA", "LEGION_ARM"):
        env.pop(k, None)
    subprocess.run(["bash", "/data/work/legion/legion-lane.sh", "2", "restart"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    return ready()


def filler(n, salt):
    unit = ("C1 %s A deterministic paragraph about calibrating sparse attention on Volta "
            "cards, repeated. " % salt)
    return (unit * (n // len(unit) + 1))[:n]


def health(tag):
    try:
        h = get("/health")
    except Exception as e:
        log("health-error", at=tag, err=str(e))
        return {}
    want = ("state_cache_hit", "state_cache_miss", "states_ok", "blobs_ok", "pending_bytes")
    d = {}
    # /health nests the tier counters under `conv_tier` - a flat read finds nothing and quietly
    # reports a boot with no counters at all, which is the worst kind of green.
    src = h.get("conv_tier") if isinstance(h.get("conv_tier"), dict) else h
    for k in want:
        for probe in (k, "conv_" + k):
            if probe in src:
                d[k] = src[probe]
                break
    if not d:
        d = {k: v for k, v in src.items() if "state" in k or "pending" in k}
    log("health", at=tag, **d)
    return d


def main():
    assert restart(), "boot failed"
    health("boot")

    # phase 1: the short-query ladder - run 1 dumps, runs 2/3 revive the same anchors.
    for run in range(3):
        walls, shas = [], []
        for q in QS:
            w, d = ask(q)
            txt = answer(d)
            walls.append(round(w, 3))
            shas.append(hashlib.sha256(txt.encode()).hexdigest()[:16])
        log("det-run", run=run, walls=walls, shas=shas)
    health("after-det")

    # phase 2: one deep session, follow-up turns on the same 8192 anchor.
    convo = filler(40000, "S1")
    for i, tn in enumerate(["Question A: reply ok", "Question B: reply ok",
                            "Question C: reply ok", "Question D: reply ok"]):
        w, d = ask(convo + "\n" + tn + "\nReply with just: ok", mt=8)
        u = d.get("usage", {})
        det = u.get("prompt_tokens_details")
        cached = det.get("cached_tokens") if isinstance(det, dict) else u.get("cached_tokens")
        log("deep-turn", i=i, wall=round(w, 3), prompt_tokens=u.get("prompt_tokens"),
            cached_tokens=cached)
        convo = convo + "\n" + tn + "\n" + answer(d)
        time.sleep(20)  # let the tier writer land the sidecar this turn produced
    health("after-deep")
    out.close()
    open(DONE, "w").write("ok\n")
    print("C1-LADDER-DONE", TAG, flush=True)


if __name__ == "__main__":
    sys.exit(main())
