"""Aggregate decode tokens/s against rows in window, at the shape the lane actually serves.

S75 read the production formation bill: 97.2 % of windows hold one row, `veto_lend` and
`veto_cache` are zero, and every window that did hold two rows formed. So the scheduler is not the
binding constraint at today's concurrency, and the number that decides "how many full-window
streams should this lane carry" has never been measured here: what one row earns, and what two,
four and six earn together. §54's Volta lesson (each added row costs ~1.5x its share because of
multi-row QSA scoring) and §69's synthetic bands (tg 0.3-4.1 at six to thirteen rows) are the two
ends of a curve that needs its middle.

Each phase: drain, then run `R` rows that each decode `RC_TOKENS` on their own deep conversation,
and report the makespan. The work per phase is proportional to R, so the rate is tokens/s over the
phase wall, and the row count is read from the engine rather than assumed.

Conversations are built once (a cold prefill each) and reused, so a later phase re-sends a cached
prefix plus a short new turn: the deep rows are deep in the same way production's are, and the
phase does not pay a cold prefill per row.

env: LB_URL, LB_API_KEY, LB_MODEL, RC_ROWS, RC_TOKENS, RC_CHARS, RC_TURN, RC_SETTLE, RC_DRAIN,
     RC_SALT (fix it to re-send the same corpus and hit the prefix cache instead of re-prefilling)
"""
import json
import os
import secrets
import statistics as ST
import threading
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8090")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next")
ROWS = [int(r) for r in os.environ.get("RC_ROWS", "1 2 4 6").split()]
TOKENS = int(os.environ.get("RC_TOKENS", "2000"))
CHARS = int(os.environ.get("RC_CHARS", "150000"))
TURN = int(os.environ.get("RC_TURN", "1200"))
SETTLE = float(os.environ.get("RC_SETTLE", "6"))
DRAIN = float(os.environ.get("RC_DRAIN", "300"))
SALT = os.environ.get("RC_SALT") or secrets.token_hex(6)


def log(rec):
    print(json.dumps(rec), flush=True)


log(dict(tag="start", salt=SALT, rows=ROWS, tokens=TOKENS, chars=CHARS))


def post(messages, gen):
    body = json.dumps({"model": MODEL, "max_tokens": gen, "temperature": 0,
                       "messages": messages}).encode()
    req = urllib.request.Request(f"{URL}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=7200) as r:
        d = json.load(r)
    u = d.get("usage", {})
    tim = d.get("timings") or {}
    return dict(wall=round(time.time() - t0, 3), ptok=u.get("prompt_tokens"),
                cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                comp=u.get("completion_tokens") or 0,
                pf=round(float(tim.get("prompt_ms") or 0) / 1000.0, 3))


def stats():
    req = urllib.request.Request(f"{URL}/v1/stats", headers={"Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        e = json.load(r).get("engine", {})
    return dict(gen=e.get("generated_tokens", 0), running=e.get("running", 0),
                prefilling=e.get("prefilling", 0), decoding=e.get("decoding", 0),
                waiting=e.get("waiting", 0))


def drain():
    t0 = time.time()
    while time.time() - t0 < DRAIN:
        s = stats()
        if not s["running"] and not s["waiting"]:
            return round(time.time() - t0, 1)
        time.sleep(1.0)
    return -round(time.time() - t0, 1)


def deep_corpus(i):
    return "".join(f"row {i} item {j}: the sensor grid reported drift of {j*7%97} units and was "
                   f"recalibrated on 2026-12-{j%28+1:02d}. " for j in range(CHARS // 118 + 1))


def row_worker(conv, out, i):
    r = post(conv, TOKENS)
    r.update(tag="row", i=i, tps=round(r["comp"] / max(1e-6, r["wall"]), 2))
    out.append(r)
    log(r)


convs = []
for i in range(max(ROWS)):
    conv = [{"role": "user", "content": f"[rc {SALT} r{i}] {deep_corpus(i)}\nSummarise line 3 only."}]
    req = json.dumps({"model": MODEL, "max_tokens": 64, "temperature": 0,
                      "messages": conv}).encode()
    q = urllib.request.Request(f"{URL}/v1/chat/completions", data=req,
                               headers={"Content-Type": "application/json",
                                        "Authorization": f"Bearer {KEY}"})
    t0 = time.time()
    with urllib.request.urlopen(q, timeout=7200) as x:
        d = json.load(x)
    log(dict(tag="build", i=i, wall=round(time.time() - t0, 2),
             ptok=d["usage"]["prompt_tokens"], comp=d["usage"]["completion_tokens"]))
    conv.append({"role": "assistant", "content": d["choices"][0]["message"]["content"][:200]})
    convs.append(conv)

results = []
for R in ROWS:
    drain()
    for conv in convs[:R]:
        add = "".join(f"note {R}.{j}: valve {j*13%61} held at {j*3%41} kPa. "
                      for j in range(TURN // 52 + 1))
        conv.append({"role": "user", "content": f"{add}Continue."})
    out = []
    threads = [threading.Thread(target=row_worker, args=(convs[i], out, i)) for i in range(R)]
    t0 = time.time()
    gen0 = stats()["gen"]
    for th in threads:
        th.start()
    time.sleep(SETTLE)
    rows = []
    while any(th.is_alive() for th in threads):
        rows.append(stats()["decoding"])
        time.sleep(2.0)
    for th in threads:
        th.join(timeout=1800)
    mk = round(time.time() - t0, 3)
    gen = stats()["gen"] - gen0
    rec = dict(tag="phase", rows=R, makespan=mk, gen=gen, agg=round(gen / max(1e-6, mk), 2),
               per_row=round(gen / R / max(1e-6, mk), 2),
               rows_eng_med=ST.median(rows) if rows else 0,
               comp=sum(r["comp"] for r in out), target=R * TOKENS,
               pf_med=ST.median(r["pf"] for r in out) if out else 0,
               ok=len(out) == R and sum(r["comp"] for r in out) >= 0.9 * R * TOKENS)
    log(rec)
    results.append(rec)

drain()
print("ROWCURVE-SUMMARY", flush=True)
base = next((r["per_row"] for r in results if r["rows"] == ROWS[0]), None)
for r in results:
    fold = r["per_row"] / base if base and r["ok"] else 0
    print(f"  rows={r['rows']:>2} agg={r['agg']:7.2f} tok/s  per_row={r['per_row']:6.2f}"
          f"  vs_single={fold:5.2f}x  makespan={r['makespan']:7.1f}  rows_eng={r['rows_eng_med']}"
          f"  ok={r['ok']}", flush=True)
print("ROWCURVE-DONE", flush=True)
