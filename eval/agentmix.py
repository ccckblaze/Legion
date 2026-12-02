"""Agent-mix harness: the price of prefill arrivals on deep-window aggregate tg.

N deep sessions decode continuously inside ONE run; the measurement is split into two
windows of the same run - one quiet, one with short requests arriving - so the comparison
is paired inside a single boot, single cache state, single pipeline shape.

The gate under test is `can = prefilling.is_empty() && !self.lent && exec.can_pipe()`
(src/engine/lm/pipe.rs:148): any pending prompt drops the engine out of pipelined rounds
and back to whole steps.  Read the log alongside this output: `piped round timing` lines
should be dense in the quiet window and thin or absent in the arrival window.

Warming is a barrier, not a fixed sleep: the first window only opens once every deep stream
has emitted its first token (deep prefill on this box is minutes, and a fixed sleep would
measure prefill instead of decode).

Tokens are counted as `reasoning_text.delta` **plus** `output_text.delta`.  This model reasons
before answering, and the budget can be spent entirely on reasoning (measured on dev 2026-12-03:
300/300 deltas were reasoning, 0 output).  The engine decodes both, so the aggregate a
multi-agent caller gets is the sum; `deepdec.py`'s output-only count is the answer rate, not the
decode rate, and stays that way for continuity with the F-series baselines.

Env:
  LB_URL, LB_API_KEY, LB_MODEL       endpoint
  AM_DEEP_C       deep streams (default 4)
  AM_DEEP_WIN     prompt tokens per deep stream (default 131072)
  AM_CALIB        chars per token for the filler text (default 4.818, measured 2026-12-03)
  AM_WARM_MAX     seconds to wait for all streams to reach decode (default 1800)
  AM_SETTLE       seconds after the barrier before windowing (default 30)
  AM_WIN_S        window length (default 60)
  AM_GAP_S        seconds between the two windows (default 20)
  AM_ORDER        quiet,arrivals | arrivals,quiet  (default quiet,arrivals)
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

UNIT = (
    "The reservoir at Keskiden discharges through three sluices, each fitted with a "
    "twin-leaf gate whose bearing load is rated by the county engineer every spring. "
)
ASK = (
    "\n\nFrom the passage above, list every maintenance item an engineer would check on "
    "these sluices, numbered, one short line each, starting at 1 and going as far as you can."
)

CALIB = float(os.environ.get("AM_CALIB", "4.818"))
DEEP_C = int(os.environ.get("AM_DEEP_C", "4"))
DEEP_WIN = int(os.environ.get("AM_DEEP_WIN", "131072"))
WARM_MAX = float(os.environ.get("AM_WARM_MAX", "1800"))
SETTLE = float(os.environ.get("AM_SETTLE", "30"))
WIN_S = float(os.environ.get("AM_WIN_S", "60"))
GAP_S = float(os.environ.get("AM_GAP_S", "20"))
ORDER = [x.strip() for x in os.environ.get("AM_ORDER", "quiet,arrivals").split(",")]
ARR_WIN = int(os.environ.get("AM_ARR_WIN", "8192"))
ARR_EVERY = float(os.environ.get("AM_ARR_EVERY", "10"))
ARR_OUT = int(os.environ.get("AM_ARR_OUT", "128"))

# Emission timeline: (relative seconds, stream tag). One entry per output token.
_lock = threading.Lock()
_emitted = []
_t0 = time.time()
_stop = threading.Event()
_live = set()
_ttft = {}
_kinds = {"reasoning": 0, "output": 0}


def filler(tag, tokens):
    chars = int(tokens * CALIB)
    return tag + ": " + (UNIT * (chars // len(UNIT) + 1))[:chars] + ASK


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


def deep_stream(tag):
    body = {
        "model": MODEL,
        "input": filler(tag, DEEP_WIN),
        "max_output_tokens": 12000,
        "temperature": 0,
        "stream": True,
    }
    n = 0
    ttft = None
    try:
        with post("/v1/responses", body, stream=True) as r:
            for raw in r:
                if _stop.is_set():
                    break
                line = raw.decode("utf-8", "replace").strip()
                if "reasoning_text.delta" in line:
                    kind = "reasoning"
                elif "output_text.delta" in line:
                    kind = "output"
                else:
                    continue
                now = time.time() - _t0
                if ttft is None:
                    ttft = now
                    with _lock:
                        _live.add(tag)
                        _ttft[tag] = now
                n += 1
                with _lock:
                    _kinds[kind] += 1
                    _emitted.append((now, tag))
    except Exception as exc:  # noqa: BLE001
        with _lock:
            _emitted.append((-1.0, "ERR:" + repr(exc)[:80]))
    return tag, n, ttft


def arriver(period, deadline):
    out = {"n": 0, "err": 0}
    body = {
        "model": MODEL,
        "input": filler("ARR", ARR_WIN),
        "max_output_tokens": ARR_OUT,
        "temperature": 0,
    }
    while time.time() < deadline and not _stop.is_set():
        try:
            with post("/v1/responses", body) as r:
                r.read()
            out["n"] += 1
        except Exception:  # noqa: BLE001
            out["err"] += 1
        time.sleep(period)
    return out


def per_stream(a, b):
    out = {}
    with _lock:
        snap = list(_emitted)
    for (t, tag) in snap:
        if a <= t < b and not tag.startswith("ERR"):
            out[tag] = out.get(tag, 0) + 1
    return {k: round(v / max(b - a, 0.001), 2) for k, v in sorted(out.items())}


def main():
    threads = []
    for i in range(DEEP_C):
        th = threading.Thread(target=deep_stream, args=("D%d" % i,))
        th.daemon = True
        th.start()
        threads.append(th)

    barrier = _t0 + WARM_MAX
    while time.time() < barrier:
        with _lock:
            ready = len(_live) >= DEEP_C
        dead = sum(1 for th in threads if not th.is_alive())
        if ready or dead:
            break
        if int(time.time() - _t0) % 30 == 0:
            sys.stderr.write("[%s] warming live=%d dead=%d\n" % (time.strftime("%H:%M:%S"), len(_live), dead))
            sys.stderr.flush()
        time.sleep(1.0)
    if dead and not ready:
        with _lock:
            _emitted.append((-1.0, "ERR:stream-exited-early:%d/%d" % (dead, DEEP_C)))
    with _lock:
        warmed = sorted(_ttft.items())
    clock = time.time() - _t0 + SETTLE
    sys.stderr.write("[%s] barrier done live=%d windows %.0f-%.0f / %.0f-%.0f\n" % (
        time.strftime("%H:%M:%S"), len(warmed), clock, clock + WIN_S,
        clock + GAP_S + WIN_S, clock + GAP_S + 2 * WIN_S))
    sys.stderr.flush()

    windows = []
    for name in ORDER:
        if windows:
            clock += GAP_S
        a, b = clock, clock + WIN_S
        deadline = _t0 + b
        arr = None
        if name == "arrivals":
            arr = threading.Thread(target=arriver, args=(ARR_EVERY, deadline))
            arr.daemon = True
            arr.start()
        while time.time() - _t0 < b:
            time.sleep(0.5)
        if arr is not None:
            arr.join()
        ps = per_stream(a, b)
        toks = sum(int(v * (b - a)) for v in ps.values())
        windows.append({
            "phase": name,
            "t": [round(a, 1), round(b, 1)],
            "unix": [round(_t0 + a, 1), round(_t0 + b, 1)],
            "agg_tok_s": round(sum(ps.values()), 2),
            "per_stream": ps,
            "tokens~": toks,
            "arrivals": int((b - a) / ARR_EVERY) if name == "arrivals" else 0,
        })
        clock = b
    with _lock:
        errs = [t for (_, t) in _emitted if t.startswith("ERR")]
    _stop.set()
    print(json.dumps({"windows": windows, "errors": errs[:3],
                      "ttft": [[k, round(v, 1)] for (k, v) in warmed],
                      "kinds": dict(_kinds),
                      "cfg": {
        "deep_c": DEEP_C, "deep_win": DEEP_WIN, "calib": CALIB,
        "arr_win": ARR_WIN, "arr_every": ARR_EVERY, "arr_out": ARR_OUT,
    }}, indent=1))


main()
