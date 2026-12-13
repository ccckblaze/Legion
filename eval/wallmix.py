"""Mixed-shape ruler for the decode-wall budget (AC922, 2026-12-13).

Why this fixture exists. The cold-storm ruler (`aggarm8.py`) warms prefixes with `max_tokens: 1`
and starts the decode band only after every prompt has landed, so `prefilling` and `decoding` are
never both non-empty; the wall budget's first guard (`if prefilling.is_empty() || decoding.is_empty()
{return}`, src/engine/lm.rs:8668) returns before any gate is read. A grant count of zero there is a
property of the fixture, not of production, where an agent chain decodes while new content is still
being read.

What it measures, and why a box rather than a completion. The budget is a claim on a
prompt-bearing step's wall: `share` of the step's wall goes to decode-only rounds, so a higher share
must move wall time from prefill to decode. Reading only the decode side would then be self-fulfilling,
so each arm is timed over a fixed wall and read on both sides of the transfer:

  * decode credits: tokens the decoding rows actually emitted inside the box (counted client side,
    which is exact for a stream);
  * prefill progress: the delta of the engine's own `legion_engine_model_bytes{phase="prefill"}`,
    the weight bytes it moved on prompt work. Bytes rather than tokens because a prompt that the box
    cuts short never reports `usage`; within one boot, one model and one shape the bytes/token
    factor is constant, so the ratio of two arms' byte rates *is* the ratio of their prompt-token
    rates;
  * the wall ledger deltas (grants / rounds / ms / blocked), which separate "the budget fired and
    bought rounds", "the cold gate refused it" and "the shape never asked";
  * the cold prompts that did land inside the box, with their walls and prompt tokens.

Shape per round: N decoding rows revived from the conv-tier (resident prefix, so they generate from
the first step) plus M cold deep prompts started two seconds later. The share itself is written to
`LEGION_DECODE_WALL_SHARE_FILE` between rounds (src/engine/lm.rs:12208 reads it per step), so every
arm shares the boot, the tier, the cache fill and the corpus; this box drifts +-15 % boot to boot on
an identical fixture, which is why the file exists. Arms alternate, so each nonzero arm is compared
with the zero arms beside it rather than with a mean.

env: WM_URL WM_KEY|LB_API_KEY WM_MODEL WM_SEED WM_DEC_WIN WM_N_DEC WM_DTOK
     WM_COLD_WIN WM_N_COLD WM_BOX WM_ARMS WM_SHARE_FILE WM_OUT WM_SKIP_WARM WM_TIMEOUT
"""

import http.client
import json
import os
import re
import threading
import time
import urllib.request

BASE = os.environ.get("WM_URL", "http://127.0.0.1:8099").rstrip("/")
KEY = os.environ.get("WM_KEY") or os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("WM_MODEL", "qwen3.8-flash-next-test")
SEED = int(os.environ.get("WM_SEED", "20261213"))
DEC_WIN = int(os.environ.get("WM_DEC_WIN", "65536"))
N_DEC = int(os.environ.get("WM_N_DEC", "2"))
# A ceiling, not the ruler: rows are cancelled when the box closes, so DTOK only has to exceed what
# the fastest arm can emit in WM_BOX (2 rows x ~30 tok/s x 240 s = 14400).
DTOK = int(os.environ.get("WM_DTOK", "40000"))
COLD_WIN = int(os.environ.get("WM_COLD_WIN", "131072"))
N_COLD = int(os.environ.get("WM_N_COLD", "2"))
BOX = int(os.environ.get("WM_BOX", "240"))
ARMS = [a.strip() for a in os.environ.get("WM_ARMS", "0,90,0,90").split(",") if a.strip()]
SHARE_FILE = os.environ.get("WM_SHARE_FILE", "/tmp/legion-wshare")
OUT = os.environ.get("WM_OUT", "")
SKIP_WARM = os.environ.get("WM_SKIP_WARM") == "1"
REQ_TOUT = int(os.environ.get("WM_TIMEOUT", "9000"))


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
      "%d cold prompts x %d tok | box %d s | arms %s"
      % (RATIO, N_DEC, DEC_WIN, DTOK, N_COLD, COLD_WIN, BOX, ",".join(ARMS)), flush=True)

DEC_PROMPTS = [prompt_text(DEC_WIN, 10 + i) for i in range(N_DEC)]
COLD_PROMPTS = [[prompt_text(COLD_WIN, 100 + 10 * r + j) for j in range(N_COLD)]
                for r in range(len(ARMS))]


def set_share(value):
    with open(SHARE_FILE, "w") as fh:
        fh.write(value)
    with open(SHARE_FILE) as fh:
        got = fh.read().strip()
    assert got == value, "share file holds %r, not %r" % (got, value)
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


def stream_row(prompt, out, stop, max_tokens=DTOK):
    """Streams one row, counting tokens, until the box closes.

    Two things the ruler depends on. The count is written into `out` as it grows, so the box can be
    read at its deadline instead of at the row's end. And closing the connection from the measuring
    thread has to *interrupt* the row: a blocked socket read does not observe an Event, so the stream
    is opened through `http.client` and closed explicitly - the engine then reads a closed stream as a
    cancelled sequence (src/engine/lm.rs:12698) and releases the row. Without that, a prompt that the
    box cut short stays in the window through the next round, and every later arm inherits it.
    """
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "stream": True,
            # Without this the final chunk carries no usage, so a prompt that the box cuts short
            # reports no prompt_tokens and prefill progress could only be read from weight bytes.
            "stream_options": {"include_usage": True}}
    data = json.dumps(body).encode()
    host = BASE.split("://", 1)[1]
    t0 = time.time()
    out.update(start=t0, tokens=0, t_first=None, ttft=None, err=None, ptok=None, wall=None,
               cancelled=False)
    n = 0
    conn = http.client.HTTPConnection(host, timeout=REQ_TOUT)
    out["conn"] = conn
    try:
        conn.request("POST", "/v1/chat/completions", body=data,
                     headers={"Content-Type": "application/json",
                              "Authorization": "Bearer " + KEY, "Accept": "text/event-stream"})
        resp = conn.getresponse()
        while True:
            if stop.is_set():
                break
            try:
                line = resp.readline()
            except Exception:
                break  # the box closed the connection
            if not line:
                break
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
                now = time.time()
                if out["t_first"] is None:
                    out["t_first"] = now
                    out["ttft"] = round(now - t0, 2)
                n += 1
                out["tokens"] = n
            if ch.get("finish_reason") and out["wall"] is None:
                out["wall"] = round(now - t0, 1)
    except Exception as e:
        if not stop.is_set():
            out["err"] = str(e)[:200]
        else:
            out["cancelled"] = True
    finally:
        try:
            conn.close()
        except Exception:
            pass


def prewarm():
    """Put the decoding rows' prefixes back in the window before measuring them: a round ends by
    cancelling its rows, and a cancelled sequence loses its place in the running set, so round r+1
    would otherwise start by re-prefilling its own decode prompts - a different shape."""
    if SKIP_WARM:
        return
    for p in DEC_PROMPTS:
        d = {}
        stream_row(p, d, threading.Event(), max_tokens=1)


def round_run(arm, colds):
    share = set_share(arm)
    time.sleep(3)
    prewarm()
    time.sleep(2)
    m0 = metrics()
    rows, crows, th = [], [], []
    stop = threading.Event()
    for i, p in enumerate(DEC_PROMPTS):
        d = {"i": i}
        rows.append(d)
        th.append(threading.Thread(target=stream_row, args=(p, d, stop)))
        th[-1].start()
    time.sleep(2)  # the decoding rows have to be in the window before the prompts arrive
    t_start = time.time()
    for j, p in enumerate(colds):
        d = {"j": j}
        crows.append(d)
        th.append(threading.Thread(target=stream_row, args=(p, d, stop, 1)))
        th[-1].start()
    deadline = t_start + BOX
    while time.time() < deadline:
        time.sleep(1)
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
    time.sleep(10)
    m2 = metrics()  # hygiene: the window has to be empty before the next round prewarms
    delta = {}
    for k in m1:
        v0, v1 = m0.get(k), m1[k]
        delta[k] = None if (v0 is None or v1 < v0) else round(v1 - v0, 1)
    credits = sum(d["in_box"] for d in rows)
    pf = delta.get("model_bytes_prefill")
    dl = delta.get("model_bytes_decode")
    landed = [c for c in crows if c.get("ptok")]
    return {
        "arm": arm, "share": share, "t": time.strftime("%H:%M:%S"), "box_s": box,
        "dec": [{"tok_s": d.get("tok_s"), "own_rate": d.get("own_rate"), "ttft": d.get("ttft"),
                 "tokens": d.get("in_box"), "ended": d.get("ended"), "err": d.get("err")}
                for d in rows],
        "cold": [{"wall": c.get("wall"), "ptok": c.get("ptok"), "err": c.get("err")}
                 for c in crows],
        "agg_credits_per_s": round(credits / box, 2) if box else None,
        "dec_credits": credits,
        "prefill_Mb": round(pf / 1e6, 1) if pf is not None else None,
        "prefill_Mb_s": round(pf / 1e6 / box, 1) if pf is not None and box else None,
        "decode_Mb": round(dl / 1e6, 1) if dl is not None else None,
        "decode_Mb_s": round(dl / 1e6 / box, 1) if dl is not None and box else None,
        "cold_landed": len(landed),
        "pp_tok_s": (round(sum(c["ptok"] for c in landed) / max(1.0, max(c["wall"] for c in landed)), 1)
                     if landed else None),
        "drain_running": m2.get("running"), "drain_waiting": m2.get("waiting"),
        "ledger": {k: delta.get("wall_" + k) for k in ("grants", "rounds", "ms", "blocked",
                                                       "max_rows", "max_budget_ms")},
        "after": m1,
    }


rec = []
for r, arm in enumerate(ARMS):
    out = round_run(arm, COLD_PROMPTS[r])
    if out.get("prefill_Mb_s") is not None and out.get("decode_Mb_s") is not None:
        out["total_Mb_s"] = round(out["prefill_Mb_s"] + out["decode_Mb_s"], 1)
    rec.append(out)
    lg = out["ledger"]
    print("round %d share=%s: box %s s | dec credits %s (%s/s) | per-row %s tok/s (own %s) | "
          "ttft %s | prefill %s Mb/s | decode %s Mb/s | total %s Mb/s | cold landed %d/%s pp %s | "
          "ledger g=%s r=%s ms=%s blk=%s maxrows=%s | after cancel running=%s waiting=%s"
          % (r, arm, out["box_s"], out["dec_credits"], out["agg_credits_per_s"],
             [x["tok_s"] for x in out["dec"]], [x["own_rate"] for x in out["dec"]],
             [x["ttft"] for x in out["dec"]], out["prefill_Mb_s"], out["decode_Mb_s"],
             out.get("total_Mb_s"), out["cold_landed"], [c["wall"] for c in out["cold"]],
             out["pp_tok_s"], lg["grants"], lg["rounds"], lg["ms"], lg["blocked"],
             lg["max_rows"], out["drain_running"], out["drain_waiting"]), flush=True)

set_share(ARMS[0])


def median(rows, key):
    v = sorted(r[key] for r in rows if r.get(key))
    if not v:
        return None
    n = len(v)
    return v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2


z, a = [r for r in rec if r["arm"] == "0"], [r for r in rec if r["arm"] != "0"]
if z and a:
    print("== paired read (median of the %d unarmed rounds vs the %d armed ones)"
          % (len(z), len(a)), flush=True)
    for key, name in (("agg_credits_per_s", "decode credits/s"),
                      ("prefill_Mb_s", "prefill weight Mb/s"),
                      ("decode_Mb_s", "decode weight Mb/s"),
                      ("total_Mb_s", "prefill+decode weight Mb/s")):
        x, y = median(z, key), median(a, key)
        if x and y:
            print("   %-26s %10.2f -> %10.2f  (%+.1f %%)" % (name, x, y, (y / x - 1) * 100), flush=True)
    # Two currencies, because a decode token and a prompt token are not the same work: the credit
    # price of the prompt work forgone says what the box bought with the wall it moved, and the
    # total byte rate says whether the engine did more work in the box at all (a pure reallocation
    # of the same step time leaves that sum flat, in which case this is a fairness lever, not a
    # throughput lever, and it belongs behind the scheduler rather than in front of it).
    ca, cb = median(z, "agg_credits_per_s"), median(a, "agg_credits_per_s")
    pa, pb = median(z, "prefill_Mb_s"), median(a, "prefill_Mb_s")
    if ca and cb and pa and pb:
        gb = (pa - pb) * (median(z, "box_s") or BOX) / 1e3
        ta, tb = median(z, "total_Mb_s"), median(a, "total_Mb_s")
        print("   exchange: decode %+.1f %% | prefill %+.1f %% | %s | total weight bytes %s"
              % ((cb / ca - 1) * 100, (pb / pa - 1) * 100,
                 ("%.2f credits per Gb of prompt work forgone" % ((cb - ca) / gb)) if gb > 0
                 else "prefill did not fall",
                 ("%+.1f %%" % ((tb / ta - 1) * 100)) if (ta and tb) else "n/a"), flush=True)
    lgz, lga = median(z, "ledger") or {}, median(a, "ledger") or {}
    print("   ledger: unarmed grants=%s rounds=%s blocked=%s | armed grants=%s rounds=%s blocked=%s"
          % (lgz.get("grants"), lgz.get("rounds"), lgz.get("blocked"),
             lga.get("grants"), lga.get("rounds"), lga.get("blocked")), flush=True)

if OUT:
    with open(OUT, "w") as f:
        json.dump(rec, f, indent=1)
    print("wrote " + OUT, flush=True)
