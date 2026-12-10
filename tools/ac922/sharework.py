"""Price the decode-wall budget as finished work rather than as a window.

A window is the wrong denominator here: the background rows are an unbounded token source, so
dividing the tokens in a window by that window's length scores the arm that stalled the longest as
the busiest one. In the S72 run share 90 read 95.7 tok/s against share 0's 78.7, while its probe took
32.3 s instead of 6.3 s - the fillers were not faster, they were merely measured for longer.

So fix the work instead. `SW_FILLERS` rows each decode a capped budget, and the fixture keeps
issuing warm turns on a deep conversation until that background drains. An arm's makespan is the
time the machine needed for the same body of decode work, and the probes it completed inside it are
additional work it absorbed for nothing. The win condition is a shorter makespan at no fewer probes;
share 0 has to be checked against that, not against a rate.

Sequence:

  build the deep conversation once, cold, untimed   -> every arm prefills the same cached prompt
  for every arm, in rotated order:
      write the share, drain until nothing is in flight, then
          start SW_FILLERS rows with a capped budget and offer exactly SW_PROBES warm turns
          (+SW_ADD new tokens each, one at a time) to them
      record the wall until the SW_PROBES-th turn returned, and until the rows also drained

The offered load is the same in every arm, which is what makes the wall comparable: "run turns until
the background finishes" is not, because the arm that holds the prompt longest simply serves less of
it (S73: share 90 cleared its 10 000 background tokens in 120.8 s with 4 turns done, share 45 in
174.9 s with 20 - the shorter wall had bought 16 fewer answered prompts, not a faster machine). Two
numbers per arm, both under equal load: the foreground makespan and the total one.

The conversation is restored between arms, so prompt size and cache state are the same in each.

env: LB_URL, LB_API_KEY, LB_MODEL, SW_SHARE_FILE, SW_ARMS, SW_REPS, SW_FILLERS, SW_FILL_TOKENS,
     SW_PROBES, SW_CHARS, SW_ADD, SW_SETTLE, SW_DRAIN, SW_MAX_SECONDS
"""
import json
import os
import secrets
import statistics as ST
import threading
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8095")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next")
CHARS = int(os.environ.get("SW_CHARS", "150000"))
FILLERS = int(os.environ.get("SW_FILLERS", "4"))
FILL_TOKENS = int(os.environ.get("SW_FILL_TOKENS", "3000"))
ADD = int(os.environ.get("SW_ADD", "1200"))
PROBES = int(os.environ.get("SW_PROBES", "8"))
SETTLE = float(os.environ.get("SW_SETTLE", "6"))
DRAIN = float(os.environ.get("SW_DRAIN", "180"))
MAXS = float(os.environ.get("SW_MAX_SECONDS", "420"))
SFILE = os.environ.get("SW_SHARE_FILE", "/tmp/legion-wall-share-s72")
ARMS = [int(a) for a in os.environ.get("SW_ARMS", "90 45 0").split()]
REPS = int(os.environ.get("SW_REPS", "2"))
SALT = secrets.token_hex(6)
BASE = "".join(f"item {i}: the sensor grid reported drift of {i*7%97} units and was "
               f"recalibrated against the reference bench on 2026-12-{i%28+1:02d}. "
               for i in range(CHARS // 105 + 1))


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
    return dict(t0=t0, wall=round(time.time() - t0, 3), ptok=u.get("prompt_tokens"),
                cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                comp=u.get("completion_tokens"),
                pf=round(float(tim.get("prompt_ms") or 0) / 1000.0, 3),
                queue=round(float(tim.get("queue_ms") or 0) / 1000.0, 3)), d


def stats():
    req = urllib.request.Request(f"{URL}/v1/stats", headers={"Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.load(r)
    e = d.get("engine", {})
    return dict(gen=e.get("generated_tokens", 0), running=e.get("running", 0),
                prefilling=e.get("prefilling", 0), decoding=e.get("decoding", 0),
                waiting=e.get("waiting", 0))


def set_share(value):
    with open(SFILE, "w") as f:
        f.write(f"{value}\n")
        f.flush()
        os.fsync(f.fileno())


def log(rec):
    print(json.dumps(rec), flush=True)


def drain():
    """Wait out the previous arm's rows: an arm measured beside leftover work is not this arm."""
    t0 = time.time()
    while time.time() - t0 < DRAIN:
        s = stats()
        if not s["running"] and not s["waiting"]:
            return round(time.time() - t0, 1)
        time.sleep(1.0)
    return -round(time.time() - t0, 1)


def filler(i, out):
    lo = i * 1_000_000 + 1
    msgs = [{"role": "user", "content": f"[sw {SALT} f{i}] Write every integer from {lo} upward, "
                                        f"one per line, with no commentary, no blanks and no "
                                        f"stopping. Continue the sequence as far as you can."}]
    r, _ = post(msgs, FILL_TOKENS)
    r.update(tag=f"fill{i}", arm=out["arm"], tps=round((r["comp"] or 0) / max(1e-6, r["wall"]), 2))
    out["rows"].append(r)
    log(r)


def run_arm(arm, deep, seq):
    set_share(arm)
    waited = drain()
    time.sleep(1.5)
    bag = {"arm": arm, "rows": []}
    threads = [threading.Thread(target=filler, args=(i, bag)) for i in range(FILLERS)]
    t0 = time.time()
    gen0 = stats()["gen"]
    for th in threads:
        th.start()
    time.sleep(SETTLE)
    probes = []
    rows = []
    foreground = None
    for k in range(PROBES):
        if time.time() - t0 > MAXS:
            break
        seq += 1
        add = "".join(f"note {seq}.{j}: valve {j*13%61} held at {j*3%41} kPa. "
                      for j in range(ADD // 52 + 1))
        deep.append({"role": "user", "content": f"{add}Which valve number is highest?"})
        s = stats()
        rows.append(s["decoding"])
        p, dp = post(deep, 64)
        p.update(tag=f"probe{seq}", arm=arm, rows=s["decoding"], waiting=s["waiting"])
        probes.append(p)
        log(p)
        deep.append({"role": "assistant", "content": dp["choices"][0]["message"]["content"][:200]})
        if k == PROBES - 1:
            foreground = round(time.time() - t0, 3)
    for th in threads:
        th.join(timeout=900)
    makespan = round(time.time() - t0, 3)
    gen = stats()["gen"] - gen0
    fill_comp = sum(r["comp"] or 0 for r in bag["rows"])
    rec = dict(tag="arm", share=arm, drain_s=waited, foreground_s=foreground,
               probes_offered=PROBES, makespan=makespan, gen=gen,
               agg=round(gen / max(1e-6, makespan), 2), probes=len(probes),
                fill_rows=len(bag["rows"]), fill_tokens=fill_comp,
                fill_budget=FILLERS * FILL_TOKENS,
                probe_wall_med=round(ST.median(p["wall"] for p in probes), 3) if probes else None,
                probe_pf_med=round(ST.median(p["pf"] for p in probes), 3) if probes else None,
                rows_med=ST.median(rows) if rows else 0,
                ok=fill_comp >= 0.9 * FILLERS * FILL_TOKENS and len(probes) == PROBES)
    log(rec)
    return rec


# The prompt every arm re-sends: built once, cold, outside the measurement. Drained first - a fixture
# that starts while the lane still carries rows from whatever ran before it queues its cold prompt
# behind them, and the first arm then measures the previous ladder's leftovers (S72: 8 rows survived
# a killed sweep and pushed a 46 K prefill from 36 s past 255 s).
drained = drain()
log(dict(tag="pre-drain", seconds=drained))
deep = [{"role": "user", "content": f"[sw {SALT}] {BASE}\nSummarise line 3 only."}]
r, d = post(deep, 64)
r.update(tag="cold")
log(r)
deep.append({"role": "assistant", "content": d["choices"][0]["message"]["content"][:200]})

results = []
seq = 0
base_len = len(deep)
for rep in range(REPS):
    rot = ARMS[rep % len(ARMS):] + ARMS[:rep % len(ARMS)]
    for arm in rot:
        del deep[base_len:]              # same prompt, same cache state, every arm
        results.append(run_arm(arm, deep, seq))
        seq += 1

set_share(0)
log(dict(tag="post-drain", seconds=drain()))
print("SHAREWORK-SUMMARY", flush=True)
for arm in ARMS:
    every = [r for r in results if r["share"] == arm and r["probe_wall_med"] is not None]
    sel = [r for r in every if r["ok"]] or every
    if not sel:
        continue
    print(f"  share {arm:>3}  n={len(sel)}  foreground_med={ST.median(r['foreground_s'] for r in sel):7.1f}"
          f"  makespan_med={ST.median(r['makespan'] for r in sel):7.1f}"
          f"  agg_med={ST.median(r['agg'] for r in sel):6.2f}"
          f"  probe_wall_med={ST.median(r['probe_wall_med'] for r in sel):6.2f}"
          f"  probe_pf_med={ST.median(r['probe_pf_med'] for r in sel):6.2f}"
          f"  rows_med={ST.median(r['rows_med'] for r in sel):4.1f}", flush=True)
print("SHAREWORK-DONE", flush=True)
