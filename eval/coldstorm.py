#!/usr/bin/env python3
"""Cold-storm harness: N brand-new corpora prefilled at once, all decode in flight.

The reburst/mixed2 families reuse corpora, so a boot with a warm conversation tier
revives them and the storm disappears. This one builds N deterministic but unseen
corpora from a fixed seed (same text on every arm, no prior arm ever had them), fires
all N at once at full depth, and reports per-stream prompt tokens, tg, the wall, and
the aggregate. Pair it with an empty conv-disk directory to keep every arm cold.

usage: coldstorm.py <window> <n-streams> <tag> [gen]
env:   LB_URL LB_API_KEY LB_MODEL AB_TIMEOUT CS_SEED CS_IGNORE_EOS
"""
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8090")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
SEED = int(os.environ.get("CS_SEED", "20261201"))

NOUNS = ("ledger tide anchor harbour granite meridian cassette ledger-ship beacon "
         "quarry estuary barometer causeway ferryway slate pylon reservoir culvert").split()
VERBS = ("records weighs charts logs audits meters stacks indexes folds copies counts "
         "traces brackets measures notes lists marks").split()
ADJS = ("distant brackish weathered annual nocturnal iron saline glacial basalt copper "
         "grainy shaded estuarine ledgered quiet").split()
UNITS = ("metres knots decibels hectopascals nautical-miles tonnes lumens kelvins "
         "candelas becquerels ohms henries siemens").split()


def corpus(stream, chars):
    """Deterministic pseudo-prose for one stream: seeded, so every arm sees the same text."""
    rng = random.Random(SEED * 1000 + stream)
    out = []
    while sum(len(p) for p in out) < chars:
        n = len(out) + 1
        out.append(
            f"Entry {n}: the {rng.choice(ADJS)} {rng.choice(NOUNS)} {rng.choice(VERBS)} "
            f"{rng.randint(10, 999)}.{rng.randint(0, 999)} {rng.choice(UNITS)} against a "
            f"{rng.choice(ADJS)} {rng.choice(NOUNS)}, filed {rng.choice(VERBS)} twice and "
            f"read back at {rng.randint(0, 23)}:{rng.randint(0, 59)} without amendment. "
        )
    return "".join(out)[:chars]


def _hdrs():
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    return h


def chars_per_token():
    """The corpus's measured bytes per prompt token, template overhead excluded.

    2026-12-01, this corpus, this tokenizer: 3.332 at 4K, 3.309 at 16K, 3.262 at 158K
    (`prompt_tokens` from the engine's own usage against the chars `corpus()` built). The 4.2
    that stood here made every arm 28% deeper than its label, so a "123K" storm ran 158K.
    """
    return float(os.environ.get("CS_CHARS_PER_TOKEN", "3.262"))


def headroom(gen):
    """Tokens the fixture keeps out of the prompt: the completion plus the chat template.

    A request of exactly `--ctx-size` tokens of content is not a request of the window: the
    template adds its own tokens and the completion needs `gen` of them, so at the full window
    the engine answers 400 ("prompt is N tokens") without ever admitting the sequence. The
    2026-12-09 d1 arm lost all four streams in 4.7 s to exactly that. At 123K on a 262K context
    the slack hid it.
    """
    return int(os.environ.get("CS_HEADROOM_TOKENS", str(gen + 256)))


def post(i, win, gen, res):
    # One chars-per-token coefficient cannot land four streams at the same depth: the corpora
    # differ, so identical character counts tokenize apart by more than the headroom keeps, and
    # three of the four d2 streams came back 400 ("prompt is N tokens, the context is C") while
    # the fourth ran. Calibrate on the engine's own number instead of guessing again: the refusal
    # names the depth it measured, so scale the character count by target/measured and resend.
    # The corpus is a prefix-stable function of (stream, chars), so the discarded attempts neither
    # change the text the arm runs on nor leave anything in the tier.
    target = win - headroom(gen)
    chars = int(target * chars_per_token())
    tries = 0
    err = None
    while True:
        tries += 1
        body = {"model": MODEL, "messages": [{"role": "user", "content": corpus(i, chars)}],
                "max_tokens": gen, "temperature": 0, "stream": False}
        # `CS_IGNORE_EOS=1` holds every stream to `gen` tokens.  The synthetic filler is a plausible
        # document to the model, so it stops on its own after 600-700: a "gen 2048" storm measured a
        # 25 s decode phase, not a 60 s one (#459.24).  It changes only the stop rule, never what the
        # engine samples, so a rate arm can use it; a text/quality arm cannot.
        if os.environ.get("CS_IGNORE_EOS") == "1":
            body["ignore_eos"] = True
        req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers=_hdrs())
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=int(os.environ.get("AB_TIMEOUT", "3600"))) as x:
                d = json.loads(x.read().decode())
            # A calibrated success is still a success. Leaving the refusal in `err` made r1 report
            # errs=3 on a boot where all four streams finished, and `darm.sh`'s gate called it
            # STORM-FAIL on an arm that had passed.
            err = None
            break
        except Exception as e:  # noqa: BLE001 - a failed stream is a number, not a crash
            # Keep the server's own words.  An arm that loses all four streams in 4.7 s is only
            # diagnosable if the refusal reason survives: d1 (2026-12-09) recorded errs=4 with
            # nothing but "HTTPError", so the next two boots had to be spent rediscovering that an
            # exact-window prompt is over the context once the completion is counted.
            detail = ""
            try:
                detail = e.read().decode(errors="ignore")[:240]
            except Exception:  # noqa: BLE001 - not every error carries a body
                detail = str(e)[:240]
            if not detail:  # an empty body is still an answer: name the exception, not silence
                detail = str(e)[:240]
            err = (f"{type(e).__name__}: {detail}", round(time.time() - t0, 1))
            m = re.search(r"prompt is (\d+) tokens", detail) if detail else None
            over = int(m.group(1)) if m else 0
            if not over or tries >= int(os.environ.get("CS_CALIBRATE_MAX", "4")):
                break
            # Aim a little under the target: the coefficient is not exact, and a shrink that
            # lands 0.1% over still 400s. The floor is in tokens, not a fraction of `chars` -
            # at 3% of a 262144 prompt a 0.2% relative floor is 500 tokens, which is more than
            # the overflow itself, so the loop gave up and B-evict died at 262444.
            nxt = int((chars - 8 * chars_per_token()) * target / over)
            if nxt >= chars or target - nxt / chars_per_token() < 1:
                break
            chars = nxt
    if err is not None:
        res[i] = {"err": err[0], "span": err[1], "ptok": 0, "ctok": 0, "tg": 0.0, "tries": tries}
        return
    u = d.get("usage") or {}
    tm = d.get("timings") or {}
    res[i] = {"ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"),
              "tg": tm.get("predicted_per_second") or 0.0, "err": None,
              "span": round(time.time() - t0, 1), "tries": tries, "chars": chars}


def main():
    win = int(sys.argv[1]) if len(sys.argv) > 1 else 122880
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    tag = sys.argv[3] if len(sys.argv) > 3 else "cs"
    gen = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    res = [None] * n
    ths = [threading.Thread(target=post, args=(i, win, gen, res)) for i in range(n)]
    t0 = time.time()
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = round(time.time() - t0, 1)
    rows = [r for r in res if r]
    ok = [r for r in rows if not r["err"]]
    ctok = sum(r["ctok"] or 0 for r in ok)
    agg = round(ctok / wall, 1) if wall else 0.0
    tgs = [round(r["tg"], 2) for r in ok]
    out = {"tag": tag, "win": win, "n": n, "wall": wall, "agg": agg,
           "tg_all": sorted(tgs), "ptok_all": [r["ptok"] for r in ok],
           "ratio": round(max(tgs) / min(tgs), 2) if tgs and min(tgs) > 0 else None,
           "errs": n - len(ok)}
    if out["errs"]:
        out["why"] = sorted({r["err"] for r in rows if r["err"]})[:3]
    # The calibration cost at most one refusal per stream: with it every stream lands at the
    # window, so a depth claim in the arm's notes needs the fixture's own admission count.
    out["cal"] = max((r.get("tries") or 1) for r in rows) if rows else 0
    # The depth the arm really ran at, so a mis-set coefficient cannot masquerade as a result.
    ptok = [r["ptok"] for r in ok if r["ptok"]]
    out["ptok_ratio"] = round(sum(ptok) / len(ptok) / win, 4) if ptok else None
    out["cpt"] = round(chars_per_token(), 3)
    out["headroom"] = headroom(gen)
    line = json.dumps(out)
    print(line, flush=True)
    with open(f"/data/work/legion/logs/coldstorm-{tag}.jsonl", "a") as f:
        f.write(line + "\n")


if __name__ == "__main__":
    main()
