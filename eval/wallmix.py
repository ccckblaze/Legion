"""Mixed-shape ruler for the decode-wall budget (AC922, 2026-12-13).

Why this fixture exists. The cold-storm ruler (`aggarm8.py`) warms prefixes with `max_tokens: 1`
and starts the decode band only after every prompt has landed, so `prefilling` and `decoding` are
never both non-empty; the wall budget's first guard (`if prefilling.is_empty() || decoding.is_empty()
{return}`, src/engine/lm.rs:8668) returns before any gate is read. A grant count of zero there is a
property of the fixture, not of production, where an agent chain decodes while new content is still
being read.

What it measures, and why the box is a ceiling rather than the ruler. The budget is a claim on a
prompt-bearing step's wall: `share` of the step's wall goes to decode-only rounds, so a higher share
must move wall time from prefill to decode. Reading only the decode side would then be self-fulfilling,
so each arm is timed over a wall bounded both ways - it ends when every cold prompt has landed on its
own, and WM_BOX only stops the round if one never gets admitted - and it is read on both sides of the
transfer:

  * decode credits: tokens the decoding rows actually emitted inside the box (counted client side,
    which is exact for a stream);
  * prefill progress: the delta of the engine's own `legion_engine_model_bytes{phase="prefill"}`,
    the weight bytes it moved on prompt work. Bytes rather than tokens because a prompt that the box
    cuts short never reports `usage`; within one boot, one model and one shape the bytes/token
    factor is constant, so the ratio of two arms' byte rates *is* the ratio of their prompt-token
    rates;
  * the wall ledger deltas (grants / rounds / ms / blocked), which separate "the budget fired and
    bought rounds", "the cold gate refused it" and "the shape never asked";
  * the cold prompts, with the wall each one actually took to land.

Why prompts are never cancelled (the reason an earlier version of this box was wrong). The engine's
cancellation test is `cancel.is_cancelled() || out.is_closed()` (src/engine/lm.rs:12698), and
`out.is_closed()` is only discovered when the engine next *writes* to the stream. A decoding row
writes every step, so closing its socket interrupts it. A prompt row in prefill writes nothing until
it samples its first token, so cancelling it mid-prefill changes nothing: it keeps burning to its
natural end (measured: a "cancelled" 262144-token cold row was still running three minutes after the
box closed). A fixed box that closes by cancelling therefore leaves the tail of every round in the
window, and the next arm inherits it. So the round now waits for the cold rows to land, and only then
detaches the decode rows and waits for the window to actually empty before prewarming again; `drain_s`
is that wait, and it is part of the round, not of the next one.

Shape per round: N decoding rows revived from the conv-tier (resident prefix, so they generate from
the first step) plus M cold deep prompts started two seconds later. The share itself is written to
`LEGION_DECODE_WALL_SHARE_FILE` between rounds (src/engine/lm.rs:12208 reads it per step), so every
arm shares the boot, the tier, the cache fill and the corpus; this box drifts +-15 % boot to boot on
an identical fixture, which is why the file exists. Arms alternate, so each nonzero arm is compared
with the zero arms beside it rather than with a mean.

env: WM_URL WM_KEY|LB_API_KEY WM_MODEL WM_SEED WM_DEC_WIN WM_N_DEC WM_DTOK
     WM_COLD_WIN WM_N_COLD WM_BOX WM_ARMS WM_SHARE_FILE WM_OUT WM_SKIP_WARM WM_TIMEOUT
     WM_DRAIN (max seconds to wait for the window to empty, default 900)
     WM_SAME=1 (all decoding rows read one identical corpus - the sharing upper bound)
     WM_DEC_WIN may be a comma list, one depth per round, to price two depths in one boot
"""

import json
import os
import re
import threading
import time
import urllib.request
import select
import socket

BASE = os.environ.get("WM_URL", "http://127.0.0.1:8099").rstrip("/")
KEY = os.environ.get("WM_KEY") or os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("WM_MODEL", "qwen3.8-flash-next-test")
SEED = int(os.environ.get("WM_SEED", "20261213"))
# One depth per round (a single value repeats for every round). The point of the list is that the
# round's depth is the variable that decides what a decode round costs: pass 4 and pass 5r both came
# back with an in-grant aggregate of ~23-27 tok/s at 65 536 regardless of rows or routing overlap,
# which says the round's cost is per row rather than per step. If that is the row's KV read, a
# shallow row has to be cheaper, and the same boot prices both depths without the +-15 % drift.
DEC_WINS = [int(x) for x in os.environ.get("WM_DEC_WIN", "65536").split(",") if x.strip()]
DEC_WIN = DEC_WINS[0]
N_DEC = int(os.environ.get("WM_N_DEC", "2"))
# A ceiling, not the ruler: rows are cancelled when the box closes, so DTOK only has to exceed what
# the fastest arm can emit in WM_BOX (2 rows x ~30 tok/s x 240 s = 14400).
DTOK = int(os.environ.get("WM_DTOK", "40000"))
COLD_WIN = int(os.environ.get("WM_COLD_WIN", "131072"))
N_COLD = int(os.environ.get("WM_N_COLD", "2"))
BOX = int(os.environ.get("WM_BOX", "240"))
# pass 4 priced the grant at four rows and the in-grant aggregate fell (27.0 -> 22.6 tok/s) while
# the round wall grew by ~96 ms per row: inside a decode round every row pays for its own weights,
# so a window of more rows does not amortize anything. The candidate cause is MoE routing - distinct
# corpora activate distinct expert sets, so there is nothing to share. WM_SAME=1 removes that variable
# by giving every decoding row the same prompt; under greedy sampling they then emit the same ids and
# route to the same experts at every step, which is the upper bound on any within-window sharing.
# If the round wall collapses toward one row's cost, expert traffic is amortizable and the lever is
# co-scheduling rows by expert overlap; if it stays linear in rows, per-row streaming is structural.
SAME = os.environ.get("WM_SAME", "0") == "1"
ARMS = [a.strip() for a in os.environ.get("WM_ARMS", "0,90,0,90").split(",") if a.strip()]
if len(DEC_WINS) == 1:
    DEC_WINS = DEC_WINS * len(ARMS)
assert len(DEC_WINS) == len(ARMS), "WM_DEC_WIN needs one depth per arm"
SHARE_FILE = os.environ.get("WM_SHARE_FILE", "/tmp/legion-wshare")
# A second, independent arm list for `LEGION_DECODE_WALL_PIPE` (docs #60.23): the same wall budget
# bought with whole steps (0) or with the decoding groups in flight (1). It is a list beside ARMS
# rather than a boot env because the question is a paired one - the grant has to be the same grant -
# and this box drifts +-15 % between boots. Unset = every round runs the shipped path.
PIPES = [p.strip() for p in os.environ.get("WM_PIPES", "").split(",") if p.strip()]
if not PIPES:
    PIPES = ["0"] * len(ARMS)
assert len(PIPES) == len(ARMS), "WM_PIPES needs one value per arm"
PIPE_FILE = os.environ.get("WM_PIPE_FILE", "/tmp/legion-wpipe")
OUT = os.environ.get("WM_OUT", "")
SKIP_WARM = os.environ.get("WM_SKIP_WARM") == "1"
REQ_TOUT = int(os.environ.get("WM_TIMEOUT", "9000"))
DRAIN_MAX = int(os.environ.get("WM_DRAIN", "900"))
# A prewarm row only has to put the prefix back, so it must not be able to hang the pass: it is detached
# after this wall. (Prewarm rows are max_tokens=1, which never delays the measurement window.)
WARM_MAX = int(os.environ.get("WM_WARM_MAX", "1800"))
# The socket read timeout, and therefore how long a detached row takes to notice. It has to exceed the
# engine's step interval, not the token interval: a deep prompt emits *nothing* while it prefills, and
# a step of a 131072-token prompt measured 5.4-7.8 s here, so a 2 s patience killed every cold row in
# the first pass through a `readline` timeout that the read loop then swallowed. Treated as "nothing to
# read yet", never as an error.
READ_TOUT = float(os.environ.get("WM_READ_TOUT", "60"))


def post(body, timeout=REQ_TOUT):
    req = urllib.request.Request(
        BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=timeout) as f:
        return json.load(f)


def unit(i, seed):
    return ("Session marker %d. Reference block for a multi-agent benchmark on a POWER9 machine "
            "with four Tesla V100 cards. Line %d holds calibration sample %d of node %d at drift "
            "%0.3f ppm. " % (seed, i, (i * 31 + seed) % 9973, i % 4, (i * 0.0137 + seed) % 9.87))


def filler(chars, seed):
    out, k, have = [], 0, 0
    while have < chars:
        k += 1
        s = unit(k, seed)
        out.append(s)
        have += len(s)
    return "".join(out)[:chars]


def prompt_text(target_tokens, idx):
    """A distinct corpus per (depth, index, seed): nothing in it is shared with another row, so a
    row measured cold is genuinely cold and two rounds never reuse a prefix."""
    seed = SEED + 1000 * idx
    tail = "\n\nQuestion %d: count down from 90000 in plain digits, one per line." % seed
    return filler(int(target_tokens * RATIO), seed) + tail


def calib():
    """chars/token on this tokenizer, from a short probe of known length."""
    txt = filler(4000, SEED)
    r = post({"model": MODEL, "messages": [{"role": "user", "content": txt}],
              "max_tokens": 1, "temperature": 0}, timeout=900)
    pt = r["usage"]["prompt_tokens"]
    return len(txt) / float(pt) if pt else 3.1


RATIO = calib()
print("wallmix: ratio %.4f chars/token | %d decoding rows x %d tok prompt (ceiling %d) | "
      "%d cold prompts x %d tok | box %d s | arms %s | same=%d | depths %s"
      % (RATIO, N_DEC, DEC_WIN, DTOK, N_COLD, COLD_WIN, BOX, ",".join(ARMS), int(SAME),
         ",".join(str(d) for d in DEC_WINS)), flush=True)


def dec_prompts(r):
    """The decoding rows of round r. The two arms of one depth group read one identical corpus, so
    they are the same shape; different depth groups use different seeds, so a shallow round's prefix
    cannot warm a deeper round's rows."""
    depth, gi = DEC_WINS[r], list(dict.fromkeys(DEC_WINS)).index(DEC_WINS[r])
    if SAME:
        return [prompt_text(depth, 10 + 100 * gi)] * N_DEC
    return [prompt_text(depth, 10 + 100 * gi + i) for i in range(N_DEC)]


COLD_PROMPTS = [[prompt_text(COLD_WIN, 100 + 10 * r + j) for j in range(N_COLD)]
                for r in range(len(ARMS))]


def set_share(value):
    with open(SHARE_FILE, "w") as fh:
        fh.write(value)
    with open(SHARE_FILE) as fh:
        got = fh.read().strip()
    assert got == value, "share file holds %r, not %r" % (got, value)
    return got


def set_pipe(value):
    with open(PIPE_FILE, "w") as fh:
        fh.write(value)
    with open(PIPE_FILE) as fh:
        got = fh.read().strip()
    assert got == value, "pipe file holds %r, not %r" % (got, value)
    return got


COUNTERS = (r"wall_grants|wall_rounds|wall_ms|wall_blocked|wall_max_rows|wall_max_budget_ms|"
            r"running|waiting|model_bytes|model_seconds")


def metrics():
    req = urllib.request.Request(BASE + "/metrics",
                                 headers={"Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=20) as f:
        txt = f.read().decode("utf-8", "replace")
    out = {}
    for m in re.finditer(r'^legion_engine_(%s)(\{[^}]*\})?\s+(\S+)$' % COUNTERS, txt, re.M):
        name, labels, value = m.group(1), m.group(2) or "", float(m.group(3))
        ph = re.search(r'phase="([^"]+)"', labels)
        out[name if not ph else "%s_%s" % (name, ph.group(1))] = value
    return out


class _Eof(Exception):
    """The response's body is finished, for one reason or another."""


class _Reader:
    """Reads one HTTP/1.1 response body as lines, bounded by wall-clock deadlines.

    `http.client` cannot be used for this. A deep prompt emits nothing while it prefills, and the
    library's chunked-transfer reader turns the resulting socket timeout into a protocol error
    (`IncompleteRead`/`RemoteDisconnected`) instead of "no bytes yet": on a 4-card boot at 11:34 every
    cold row was recorded as failed at exactly the poll timeout, and the box ended 21 s into a 900 s
    shape. axum streams SSE with `Transfer-Encoding: chunked`, so chunk framing is decoded here and
    nothing else is. `None` from `readline` means "still alive, nothing to read"; `b""` means the
    message ended.
    """

    def __init__(self, sock):
        self.sock, self.raw, self.body, self.chunked = sock, b"", b"", False
        self.status, self.headers = self._read_headers(time.time() + REQ_TOUT)

    def _more(self, deadline):
        while True:
            t = deadline - time.time()
            if t <= 0:
                return False
            if not select.select([self.sock], [], [], min(t, 1.0))[0]:
                continue
            try:
                d = self.sock.recv(65536)
            except (TimeoutError, socket.timeout):
                continue
            except OSError:
                raise _Eof()
            if not d:
                raise _Eof()
            self.raw += d
            return True

    def _raw_line(self, deadline):
        while b"\n" not in self.raw:
            if not self._more(deadline):
                return None
        i = self.raw.index(b"\n")
        line, self.raw = self.raw[:i + 1], self.raw[i + 1:]
        return line

    def _read_headers(self, deadline):
        first = self._raw_line(deadline)
        hdrs = {}
        while True:
            ln = self._raw_line(deadline)
            if ln in (None, b"\r\n", b"\n"):
                break
            k, _, v = ln.decode("latin-1").partition(":")
            hdrs[k.strip().lower()] = v.strip()
        self.chunked = hdrs.get("transfer-encoding", "").lower() == "chunked"
        return first, hdrs

    def _deframe(self, deadline):
        if not self.chunked:
            if not self._more(deadline):
                return False
            self.body, self.raw = self.body + self.raw, b""
            return True
        while True:
            if b"\n" not in self.raw and not self._more(deadline):
                return False
            i = self.raw.index(b"\n")
            size, self.raw = self.raw[:i + 1], self.raw[i + 1:]
            try:
                n = int(size.strip().split(b";")[0], 16)
            except ValueError:
                raise _Eof()
            if n == 0:
                raise _Eof()
            while len(self.raw) < n + 2:
                if not self._more(deadline):
                    return False
            self.body += self.raw[:n]
            self.raw = self.raw[n + 2:]
            if b"\n" in self.body:
                return True

    def readline(self, deadline):
        while True:
            i = self.body.find(b"\n")
            if i >= 0:
                line, self.body = self.body[:i + 1], self.body[i + 1:]
                return line
            if not self._deframe(deadline):
                return None


def stream_row(prompt, out, stop, max_tokens=DTOK, max_wall=None):
    """Streams one row into `out` until it ends, the box closes, or `max_wall` passes.

    The count is written into `out` as it grows, so the box can be read at its deadline instead of at
    the row's end. Detaching a row means closing the socket: the engine reads a closed stream as a
    cancelled sequence (src/engine/lm.rs:12698) and releases it, which is immediate for a row that
    writes every step and does not work at all for a row still in prefill.
    """
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            # Without this the final chunk carries no usage, so a prompt that the box cuts short
            # reports no prompt_tokens and prefill progress could only be read from weight bytes.
            "stream_options": {"include_usage": True}}
    data = json.dumps(body).encode()
    hostport = BASE.split("://", 1)[1]
    host, _, port = hostport.partition(":")
    t0 = time.time()
    out.update(start=t0, tokens=0, t_first=None, ttft=None, err=None, ptok=None, wall=None,
               cancelled=False)
    n = 0
    sock = None
    try:
        sock = socket.create_connection((host, int(port or 80)), timeout=REQ_TOUT)
        out["conn"] = sock
        head = ("POST /v1/chat/completions HTTP/1.1\r\nHost: %s\r\nContent-Type: application/json\r\n"
                "Authorization: Bearer %s\r\nAccept: text/event-stream\r\nContent-Length: %d\r\n\r\n"
                % (hostport, KEY, len(data)))
        sock.sendall(head.encode() + data)
        r = _Reader(sock)
        if r.status is None or not r.status.startswith(b"HTTP/1.1 200"):
            out["err"] = "status %s" % (r.status or b"none").decode("latin-1").strip()[:80]
            return
        while True:
            now = time.time()
            if stop.is_set():
                break
            if max_wall and now - t0 > max_wall:
                out["err"] = "client wall %ds" % max_wall
                break
            try:
                line = r.readline(now + READ_TOUT)
            except _Eof:
                break
            if line is None:
                continue  # nothing this instant: the row is alive, keep waiting
            if not line:
                break  # the message ended
            if not line.startswith(b"data:"):
                continue
            try:
                d = json.loads(line[5:].decode())
            except Exception:
                continue
            u = d.get("usage")
            if u and u.get("prompt_tokens"):
                out["ptok"] = u.get("prompt_tokens")
            ch = (d.get("choices") or [{}])[0]
            dl = ch.get("delta") or {}
            got = len(dl.get("content") or "") + len(dl.get("reasoning_content") or "")
            if got:
                if out["t_first"] is None:
                    out["t_first"] = time.time()
                    out["ttft"] = round(out["t_first"] - t0, 2)
                n += 1
                out["tokens"] = n
            if ch.get("finish_reason") and out["wall"] is None:
                out["wall"] = round(time.time() - t0, 1)
    except Exception as e:
        if not stop.is_set():
            out["err"] = "%s: %s" % (type(e).__name__, str(e)[:180])
        else:
            out["cancelled"] = True
    finally:
        out["over"] = round(time.time() - t0, 1)
        if out["wall"] is None and out["ptok"] is None and not out["err"] and not stop.is_set():
            out["err"] = "stream ended before its first token"
        c = out.get("conn")
        if c is not None:
            try:
                c.close()
            except Exception:
                pass


def prewarm(prompts):
    """Put the decoding rows' prefixes back in the window before measuring them: a round ends by
    detaching its rows, and a detached sequence loses its place in the running set, so round r+1 would
    otherwise start by re-prefilling its own decode prompts - a different shape."""
    if SKIP_WARM:
        return
    for p in prompts:
        d = {}
        stream_row(p, d, threading.Event(), max_tokens=1, max_wall=WARM_MAX)


def landed(d):
    """A cold row is over once its stream ended for any reason: landed, cut short, or failed."""
    return d.get("over") is not None or d.get("wall") is not None or d.get("ptok") is not None \
        or d.get("err")


def wait_drain(limit=DRAIN_MAX):
    """Poll until the engine reports an empty window, and return (seconds, metrics).

    A round must never prewarm into a window that still holds the previous round's rows: the shape
    would then carry over. With the prompt rows no longer cancelled, this is also the only place that
    shows what an unlanded prompt really costs, so `drain_s` is recorded rather than hidden in a sleep.
    `None` means the window was still busy after `limit` s and the round is not comparable.
    """
    t0, last = time.time(), None
    while time.time() - t0 < limit:
        m = metrics()
        last = m
        if (m.get("running") or 0) == 0 and (m.get("waiting") or 0) == 0:
            return round(time.time() - t0, 1), m
        time.sleep(5)
    return None, last


def round_run(arm, pipe, colds, prompts):
    share = set_share(arm)
    pipeon = set_pipe(pipe)
    time.sleep(3)
    prewarm(prompts)
    time.sleep(2)
    m0 = metrics()
    rows, crows, th = [], [], []
    stop = threading.Event()
    for i, p in enumerate(prompts):
        d = {"i": i}
        rows.append(d)
        th.append(threading.Thread(target=stream_row, args=(p, d, stop)))
        th[-1].daemon = True   # a detached row must never be what keeps the pass alive
        th[-1].start()
    time.sleep(2)  # the decoding rows have to be in the window before the prompts arrive
    t_start = time.time()
    for j, p in enumerate(colds):
        d = {"j": j}
        crows.append(d)
        th.append(threading.Thread(target=stream_row, args=(p, d, stop, 1)))
        th[-1].daemon = True
        th[-1].start()
    deadline = t_start + BOX
    # With no prompt rows there is nothing to land, so the box is the whole measurement: a round of
    # `pass 7` is a pure decode window, which is the only control that says whether the ~25 tok/s
    # in-grant rate is the engine's decode pipeline or an artefact of mixing rows with prefill.
    while time.time() < deadline and (not crows or not all(landed(c) for c in crows)):
        time.sleep(1)
    capped = time.time() >= deadline
    t_end = time.time()
    m1 = metrics()  # as of the box close, before anything leaves the window
    box = round(t_end - t_start, 1)
    for d in rows:
        d["in_box"] = d["tokens"]
        d["tok_s"] = round(d["in_box"] / box, 2) if d["in_box"] else None
        d["own_rate"] = (round(d["in_box"] / (t_end - d["t_first"]), 2)
                         if d.get("t_first") and d["in_box"] and t_end > d["t_first"] else None)
        d["ended"] = d.get("wall")
    stop.set()
    for d in rows + crows:
        c = d.pop("conn", None)
        if c:
            try:
                c.close()
            except Exception:
                pass
    for t in th:
        t.join(timeout=60)
    drain_s, m2 = wait_drain()
    if drain_s is None:
        print("   round %s: WINDOW NOT DRAINED after %d s - the next round inherits shape"
              % (arm, DRAIN_MAX), flush=True)
        m2 = metrics()
    delta = {}
    for k in m1:
        v0, v1 = m0.get(k), m1[k]
        delta[k] = None if (v0 is None or v1 < v0) else round(v1 - v0, 1)
    credits = sum(d["in_box"] for d in rows)
    pf = delta.get("model_bytes_prefill")
    dl = delta.get("model_bytes_decode")
    arrived = [c for c in crows if c.get("ptok")]
    return {
        "arm": arm, "share": share, "pipe": pipeon, "t": time.strftime("%H:%M:%S"), "box_s": box,
        "box_capped": capped, "drain_s": drain_s,
        "dec": [{"tok_s": d.get("tok_s"), "own_rate": d.get("own_rate"), "ttft": d.get("ttft"),
                 "tokens": d.get("in_box"), "ended": d.get("ended"), "err": d.get("err")}
                for d in rows],
        "cold": [{"wall": c.get("wall"), "ptok": c.get("ptok"), "err": c.get("err"),
                  "over": c.get("over"), "tokens": c.get("tokens")}
                 for c in crows],
        "cold_dropped": sum(1 for c in crows if not c.get("ptok") and not c.get("err")),
        "agg_credits_per_s": round(credits / box, 2) if box else None,
        "dec_credits": credits,
        "prefill_Mb": round(pf / 1e6, 1) if pf is not None else None,
        "prefill_Mb_s": round(pf / 1e6 / box, 1) if pf is not None and box else None,
        "decode_Mb": round(dl / 1e6, 1) if dl is not None else None,
        "decode_Mb_s": round(dl / 1e6 / box, 1) if dl is not None and box else None,
        "cold_landed": len(arrived),
        "pp_tok_s": (round(sum(c["ptok"] for c in arrived) / max(1.0, max(c["wall"] for c in arrived)), 1)
                     if arrived else None),
        "cold_wall_max": (round(max(c["wall"] for c in arrived), 1) if arrived else None),
        "drain_running": m2.get("running"), "drain_waiting": m2.get("waiting"),
        "ledger": {k: delta.get("wall_" + k) for k in ("grants", "rounds", "ms", "blocked",
                                                       "max_rows", "max_budget_ms")},
        "after": m1,
    }


rec = []
for r, arm in enumerate(ARMS):
    out = round_run(arm, PIPES[r], COLD_PROMPTS[r], dec_prompts(r))
    if out.get("prefill_Mb_s") is not None and out.get("decode_Mb_s") is not None:
        out["total_Mb_s"] = round(out["prefill_Mb_s"] + out["decode_Mb_s"], 1)
    rec.append(out)
    if OUT:                      # persist every round: an interrupted pass still has its data
        with open(OUT, "w") as f:
            json.dump(rec, f, indent=1)
    lg = out["ledger"]
    print("round %d share=%s pipe=%s win=%d: box %s s%s | dec credits %s (%s/s) | per-row %s tok/s (own %s) | "
          "ttft %s | prefill %s Mb/s | decode %s Mb/s | total %s Mb/s | cold %d/%s walls %s pp %s | "
          "ledger g=%s r=%s ms=%s blk=%s maxrows=%s | drain %s s running=%s waiting=%s"
          % (r, arm, PIPES[r], DEC_WINS[r], out["box_s"], " CAPPED" if out["box_capped"] else "",
             out["dec_credits"], out["agg_credits_per_s"],
             [x["tok_s"] for x in out["dec"]], [x["own_rate"] for x in out["dec"]],
             [x["ttft"] for x in out["dec"]], out["prefill_Mb_s"], out["decode_Mb_s"],
             out.get("total_Mb_s"), out["cold_landed"], out.get("cold_dropped"),
             [c["wall"] for c in out["cold"]],
             out["pp_tok_s"], lg["grants"], lg["rounds"], lg["ms"], lg["blocked"], lg["max_rows"],
             out["drain_s"], out["drain_running"], out["drain_waiting"]), flush=True)

def median(rows, key):
    v = sorted(r[key] for r in rows if r.get(key))
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


def led(rows, key):
    v = sorted((r["ledger"].get(key) or 0) for r in rows)
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


z, a = [r for r in rec if r["arm"] == "0"], [r for r in rec if r["arm"] != "0"]
if z and a:
    print("== paired read (median of the %d unarmed rounds vs the %d armed ones)"
          % (len(z), len(a)), flush=True)
    # `box_s` is now an outcome, not a setting: a round ends when the last cold prompt lands. So the
    # two sides of the trade are read as rates over each round's own wall, and the walls are printed
    # beside them - an arm that buys decode credits by landing prompts later has to be seen doing it.
    print("   %-26s %10.1f -> %10.1f  (%+.1f %%)"
          % ("round wall s", median(z, "box_s") or 0, median(a, "box_s") or 0,
             ((median(a, "box_s") or 0) / (median(z, "box_s") or 1) - 1) * 100), flush=True)
    for key, name in (("agg_credits_per_s", "decode credits/s"),
                      ("prefill_Mb_s", "prefill weight Mb/s"),
                      ("decode_Mb_s", "decode weight Mb/s"),
                      ("total_Mb_s", "prefill+decode weight Mb/s")):
        x, y = median(z, key), median(a, key)
        if x and y:
            print("   %-26s %10.2f -> %10.2f  (%+.1f %%)" % (name, x, y, (y / x - 1) * 100), flush=True)
    for key, name in (("pp_tok_s", "cold prompt tok/s"),):
        x, y = median(z, key), median(a, key)
        if x and y:
            print("   %-26s %10.1f -> %10.1f  (%+.1f %%)" % (name, x, y, (y / x - 1) * 100), flush=True)
    # Two currencies, because a decode token and a prompt token are not the same work. The credit
    # price of the prompt work forgone says what the box bought with the wall it moved; the total
    # byte rate says whether the engine did more work in the box at all - a pure reallocation of the
    # same step time leaves that sum flat, in which case the budget is a fairness lever and not a
    # throughput lever. eval/wallread.py prints the per-round table and the exchange from rounds.json.
    print("   ledger: unarmed grants=%s rounds=%s ms=%s blocked=%s | armed grants=%s rounds=%s "
          "ms=%s blocked=%s"
          % (led(z, "grants"), led(z, "rounds"), led(z, "ms"), led(z, "blocked"),
             led(a, "grants"), led(a, "rounds"), led(a, "ms"), led(a, "blocked")), flush=True)

set_share(ARMS[0])
set_pipe(PIPES[0])
if OUT:
    with open(OUT, "w") as f:
        json.dump(rec, f, indent=1)
    print("wrote " + OUT, flush=True)
