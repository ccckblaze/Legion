"""Agent-mix harness: what a prefill arrival costs a decoding deep band.

`DEEP_C` long sessions decode continuously inside ONE run.  The measurement cuts that run into
windows - quiet, and one with short cold prompts arriving - so the comparison is paired on one
boot, one cache state, one pipeline shape, with no boot drift between the arms.

Three things make or break this measurement, all learned the hard way on 2026-12-03:

1. the band has to still be alive.  A first version reported 0 tok/s in the arrival window
   because all four streams had reached EOS twelve seconds earlier (505/577/881/1697
   completion tokens).  So the ask is an unbounded enumeration, `max_output_tokens` is large,
   and a supervisor restarts any stream that ends anyway; every window also reports the band's
   alive coverage, so a window measured on a dead band is marked instead of believed.
2. an arriving prompt has to actually be cold.  Repeating one filler paragraph let the radix
   cache serve 8192-token arrivals in 0.2 s of prefill (2.3 s end to end), which barely touches
   the gate.  Arrival text is unique in every block, so its prefix is genuinely new.
3. tokens are `reasoning_text.delta` + `output_text.delta`.  This model reasons before it
   answers and can spend a whole budget on reasoning (measured: 300/300 reasoning, 0 output at
   4096).  The engine decodes both, so the sum is the band a multi-agent caller gets.
   (`deepdec.py` keeps its answer-only count, for continuity with the F-series baselines.)

The gate under test is `can = prefilling.is_empty() && !self.lent && exec.can_pipe()`
(src/engine/lm/pipe.rs:148): one pending prompt takes the engine out of pipelined rounds and
back to whole steps.  Read the log with `amphase.py`, which bills each phase separately.

usage: agentmix.py            env below, JSON report on stdout, progress on stderr
  LB_URL, LB_API_KEY, LB_MODEL       endpoint
  AM_DEEP_C       deep streams (default 4)
  AM_DEEP_WIN     prompt tokens per deep stream (default 131072)
  AM_DEEP_OUT     max_output_tokens per deep cycle (default 32768)
  AM_CALIB        chars per token for the filler text (default 4.818, measured 2026-12-03)
  AM_WARM_MAX     seconds to wait for all streams to reach decode (default 1800)
  AM_SETTLE       seconds after the barrier before windowing (default 45)
  AM_WIN_S        window length (default 90)
  AM_GAP_S        seconds between the windows (default 30)
  AM_ORDER        comma list of quiet|arrivals (default quiet,arrivals,quiet)
  AM_ARR_WIN      prompt tokens of each arriving request (default 8192)
  AM_ARR_EVERY    arrival period in seconds (default 10)
  AM_ARR_OUT      output tokens per arriving request (default 128)
"""

import json
import os
import sys
import threading
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8090").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")

CALIB = float(os.environ.get("AM_CALIB", "4.818"))
DEEP_C = int(os.environ.get("AM_DEEP_C", "4"))
DEEP_WIN = int(os.environ.get("AM_DEEP_WIN", "131072"))
DEEP_OUT = int(os.environ.get("AM_DEEP_OUT", "32768"))
WARM_MAX = float(os.environ.get("AM_WARM_MAX", "1800"))
SETTLE = float(os.environ.get("AM_SETTLE", "45"))
WIN_S = float(os.environ.get("AM_WIN_S", "90"))
GAP_S = float(os.environ.get("AM_GAP_S", "30"))
ORDER = [x.strip() for x in os.environ.get("AM_ORDER", "quiet,arrivals,quiet").split(",") if x.strip()]
ARR_WIN = int(os.environ.get("AM_ARR_WIN", "8192"))
ARR_EVERY = float(os.environ.get("AM_ARR_EVERY", "10"))
ARR_OUT = int(os.environ.get("AM_ARR_OUT", "128"))

UNIT = (
    "The reservoir at Keskiden discharges through three sluices, each fitted with a "
    "twin-leaf gate whose bearing load is rated by the county engineer every spring. "
)
ASK = (
    "\n\nStarting at 1, enumerate every positive integer in order, one per line, each followed "
    "by a two-word noun phrase. Do not group them, do not summarise, do not stop, and do not "
    "add a conclusion. Continue for as long as you possibly can."
)

_lock = threading.Lock()
_emitted = []                              # (relative seconds, stream tag)
_kinds = {"reasoning": 0, "output": 0}
_alive = {}                                # tag -> bool
_cycles = {}                               # tag -> completed cycles (respawns)
_live = set()                              # tags that ever emitted
_ttft = {}                                 # tag -> relative seconds of first emission
_samples = []                              # (relative seconds, streams alive then)
_arr = {"n": 0, "err": 0, "sec": []}
_t0 = time.time()
_stop = threading.Event()
_origin = [0.0]                            # start of the arrival phase, for pacing


def now():
    return time.time() - _t0


def log(msg):
    sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), msg))
    sys.stderr.flush()


def filler(tag, tokens):
    """Repeated identical prose: one long context, and cheap to re-prefill after a respawn."""
    chars = int(tokens * CALIB)
    return tag + ": " + (UNIT * (chars // len(UNIT) + 1))[:chars] + ASK


def cold_filler(n, tokens):
    """Arrival text unique in every block, so the radix cache cannot serve it."""
    out = []
    have = 0
    i = 0
    target = int(tokens * CALIB)
    while have < target:
        piece = "Case %d item %d: the %s" % (n, i, UNIT)
        out.append(piece)
        have += len(piece)
        i += 1
    return "".join(out)[:target]


def post(path, body, stream=False):
    req = urllib.request.Request(
        URL + path,
        data=json.dumps(body).encode(),
        headers={
            "content-type": "application/json",
            "authorization": "Bearer " + KEY,
            "accept": "text/event-stream" if stream else "application/json",
        },
    )
    return urllib.request.urlopen(req, timeout=3600)


def mark(tag):
    with _lock:
        if tag not in _ttft:
            _ttft[tag] = now()
            _live.add(tag)


def deep_cycle(tag):
    body = {
        "model": MODEL,
        "input": filler(tag, DEEP_WIN),
        "max_output_tokens": DEEP_OUT,
        "temperature": 0,
        "stream": True,
    }
    n = 0
    with post("/v1/responses", body, stream=True) as r:
        for raw in r:
            if _stop.is_set():
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            if "reasoning_text.delta" in line:
                kind = "reasoning"
            elif "output_text.delta" in line:
                kind = "output"
            else:
                continue
            t = now()
            mark(tag)
            with _lock:
                _kinds[kind] += 1
                _emitted.append((t, tag))
            n += 1
    return n


def deep_worker(tag):
    while not _stop.is_set():
        _alive[tag] = True
        try:
            deep_cycle(tag)
        except Exception as exc:  # noqa: BLE001
            with _lock:
                _emitted.append((-1.0, "ERR:" + repr(exc)[:90]))
            time.sleep(2.0)
        with _lock:
            _cycles[tag] = _cycles.get(tag, 0) + 1
        _alive[tag] = False


def arrworker(deadline):
    i = 0
    while now() < deadline and not _stop.is_set():
        i += 1
        body = {
            "model": MODEL,
            "input": cold_filler(int(_t0) + i, ARR_WIN) + "\n\nReply with the single word: ready",
            "max_output_tokens": ARR_OUT,
            "temperature": 0,
        }
        t = time.time()
        try:
            with post("/v1/responses", body) as r:
                r.read()
            dt = round(time.time() - t, 2)
            with _lock:
                _arr["n"] += 1
                _arr["sec"].append(dt)
        except Exception as exc:  # noqa: BLE001
            with _lock:
                _arr["err"] += 1
                _emitted.append((-1.0, "ARR-ERR:" + repr(exc)[:90]))
        until = _origin[0] + i * ARR_EVERY
        while now() < until and not _stop.is_set():
            time.sleep(0.2)


def watch():
    while not _stop.is_set():
        with _lock:
            _samples.append((now(), sum(1 for v in _alive.values() if v)))
        time.sleep(0.5)


def per_stream(a, b):
    out = {}
    with _lock:
        snap = list(_emitted)
    for (t, tag) in snap:
        if a <= t < b and not tag.startswith("ERR"):
            out[tag] = out.get(tag, 0) + 1
    return {k: round(v / max(b - a, 0.001), 2) for k, v in sorted(out.items())}


def coverage(a, b):
    with _lock:
        vals = [c for (t, c) in _samples if a <= t < b]
    if not vals:
        return 0.0, 0.0
    return float(min(vals)), sum(vals) / float(len(vals))


def main():
    for i in range(DEEP_C):
        t = threading.Thread(target=deep_worker, args=("D%d" % i,))
        t.daemon = True
        t.start()
    wt = threading.Thread(target=watch)
    wt.daemon = True
    wt.start()

    while now() < WARM_MAX:
        with _lock:
            ready = len(_live) >= DEEP_C
        if ready:
            break
        if int(now()) % 30 < 1:
            log("warming live=%d/%d" % (len(_live), DEEP_C))
        time.sleep(1.0)
    with _lock:
        ttfts = [[k, round(v, 1)] for (k, v) in sorted(_ttft.items())]
    if len(_live) < DEEP_C:
        log("barrier timed out live=%d/%d" % (len(_live), DEEP_C))
    log("barrier done ttft=%s" % (ttfts,))

    clock = now() + SETTLE
    windows = []
    for name in ORDER:
        if windows:
            clock += GAP_S
        a, b = clock, clock + WIN_S
        _origin[0] = a
        arr = None
        if name == "arrivals":
            arr = threading.Thread(target=arrworker, args=(b,))
            arr.daemon = True
            arr.start()
        while now() < b:
            time.sleep(0.5)
        if arr is not None:
            arr.join()
        ps = per_stream(a, b)
        amin, amean = coverage(a, b)
        with _lock:
            se = sorted(_arr["sec"])
        windows.append({
            "phase": name,
            "t": [round(a, 1), round(b, 1)],
            "unix": [_t0 + a, _t0 + b],
            "agg_tok_s": round(sum(ps.values()), 2),
            "per_stream": ps,
            "alive_min": amin,
            "alive_mean": round(amean, 2),
            "valid": bool(amean >= DEEP_C * 0.9),
            "arrivals": int((b - a) / ARR_EVERY) if name == "arrivals" else 0,
            "arr_wall_med_s": (se[len(se) // 2] if name == "arrivals" and se else None),
        })
        clock = b
        log("phase %s agg=%.1f alive min/mean=%.1f/%.1f valid=%s" % (
            name, windows[-1]["agg_tok_s"], amin, amean, windows[-1]["valid"]))

    with _lock:
        errs = [t for (_, t) in _emitted if t.startswith("ERR")]
        sec = sorted(_arr["sec"])
        report = {
            "windows": windows,
            "errors": errs[:3],
            "ttft": ttfts,
            "kinds": dict(_kinds),
            "arrivals": {"n": _arr["n"], "err": _arr["err"],
                         "wall_med_s": (sec[len(sec) // 2] if sec else None)},
            "respawns": dict(_cycles),
            "cfg": {"deep_c": DEEP_C, "deep_win": DEEP_WIN, "deep_out": DEEP_OUT,
                    "calib": CALIB, "arr_win": ARR_WIN, "arr_every": ARR_EVERY,
                    "arr_out": ARR_OUT, "order": ORDER},
        }
    _stop.set()
    print(json.dumps(report, indent=1))


main()
