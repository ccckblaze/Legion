"""One boot, every decode-wall-share arm: price the decode-first budget in the shape production runs.

A share is a multiplier on the wall of the step that paid it, so its price belongs to the shape and
not to the percentage. At two rows and one warm turn share 90 stretched the turn 8.2 s -> 34.5 s and
made the fillers slower as well (S71 ladder), while at eight rows in a cold storm the same share is
the only thing keeping riders sampling (#69.21, #69.23). Boots on this box drift +-15 % on identical
fixtures, which is wider than the arms being separated, so the ladder has to live inside one boot:
`LEGION_DECODE_WALL_SHARE_FILE` is re-read at every prompt-bearing step.

Sequence:

  1 cold deep prompt alone                -> pf0, the unstretched prefill of the conversation
  SW_FILLERS long-decode rows start and stay in flight
  for every repeat, the arms in a rotated order (so no arm always pays the freshest cache):
      write the share to the sweep file, then one warm turn (+SW_ADD tokens) on the deep conversation
      read `engine.generated_tokens` at both ends: what the window produced, across every row

Per arm: probe wall and prefill seconds (the latency a user feels) and the aggregate tokens/s inside
the window (what the machine earns). The rows decoded in the window is recorded with each sample - an
arm measured at another row count is not the same arm, so `ok` gates it.

env: LB_URL, LB_API_KEY, LB_MODEL, SW_SHARE_FILE, SW_ARMS, SW_REPEATS, SW_FILLERS,
     SW_FILL_TOKENS, SW_CHARS, SW_ADD, SW_GAP, SW_SETTLE, SW_MIN_ROWS
"""
import json
import os
import secrets
import statistics as ST
import threading
import time
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8097")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next")
CHARS = int(os.environ.get("SW_CHARS", "150000"))
FILLERS = int(os.environ.get("SW_FILLERS", "4"))
# Long enough to outlive the whole sweep at any arm: at four rows a filler runs ~25 tok/s, so 12 K
# tokens is ~8 min, and a filler that ends mid-ladder moves the shape being measured.
FILL_TOKENS = int(os.environ.get("SW_FILL_TOKENS", "12000"))
ADD = int(os.environ.get("SW_ADD", "1200"))
GAP = float(os.environ.get("SW_GAP", "6"))
SETTLE = float(os.environ.get("SW_SETTLE", "8"))
MIN_ROWS = int(os.environ.get("SW_MIN_ROWS", str(FILLERS)))
ARMS = [int(a) for a in os.environ.get("SW_ARMS", "90 45 0").split()]
REPEATS = int(os.environ.get("SW_REPEATS", "2"))
SFILE = os.environ.get("SW_SHARE_FILE", "/tmp/legion-wall-share")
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
    return dict(t0=t0, wall=round(time.time() - t0, 3), ptok=u.get("prompt_tokens"),
                cached=(u.get("prompt_tokens_details") or {}).get("cached_tokens"),
                comp=u.get("completion_tokens"),
                secs=float(d.get("x_legion_seconds", 0) or 0)), d


def stats():
    """The engine's counters: a token total is exact where a client only ever sees its own row."""
    req = urllib.request.Request(f"{URL}/v1/stats", headers={"Authorization": f"Bearer {KEY}"})
    with urllib.request.urlopen(req, timeout=20) as r:
        d = json.load(r)
    e = d.get("engine", {})
    return dict(gen=e.get("generated_tokens", 0), running=e.get("running"),
                prefilling=e.get("prefilling"), decoding=e.get("decoding"),
                waiting=e.get("waiting"))


def set_share(value):
    with open(SFILE, "w") as f:
        f.write(f"{value}\n")
        f.flush()
        os.fsync(f.fileno())


def log(rec):
    print(json.dumps(rec), flush=True)


def filler(i, out):
    lo = i * 100_000 + 1
    msgs = [{"role": "user", "content": f"[ss {SALT} f{i}] Write every integer from {lo} upward, "
                                        f"one per line, with no commentary, no blanks and no "
                                        f"stopping. Continue the sequence as far as you can."}]
    t0 = time.time()
    r, _ = post(msgs, FILL_TOKENS)
    r.update(tag=f"fill{i}", start=t0, tps=round(r["comp"] / max(1e-6, time.time() - t0), 2))
    out.append(r)
    log(r)


# 1: the deep conversation, cold and alone.
deep = [{"role": "user", "content": f"[ss {SALT}] {BASE}\nSummarise line 3 only."}]
r, d = post(deep, 64)
r.update(tag="cold")
log(r)
deep.append({"role": "assistant", "content": d["choices"][0]["message"]["content"][:200]})
time.sleep(GAP)

# 2: the rows whose sampling the budget is meant to be buying.
fillers = []
threads = [threading.Thread(target=filler, args=(i, fillers)) for i in range(FILLERS)]
for t in threads:
    t.start()
time.sleep(SETTLE)

# 3: the sweep, rotated so that the arm that ran first is never the same one twice.
seq = []
for rep in range(REPEATS):
    shift = rep % len(ARMS)
    seq += ARMS[shift:] + ARMS[:shift]
samples = {a: [] for a in ARMS}
for k, arm in enumerate(seq):
    set_share(arm)
    time.sleep(1.5)  # past the step that was in flight when the file changed
    add = "".join(f"note {k}.{j}: valve {j*13%61} held at {j*3%41} kPa. " for j in range(ADD // 52 + 1))
    deep.append({"role": "user", "content": f"{add}Which valve number is highest?"})
    before = stats()
    p, dp = post(deep, 64)
    after = stats()
    in_window = after["gen"] - before["gen"]
    comp = p["comp"] or 0
    rows = before["decoding"] or 0
    rec = dict(tag=f"probe{k}", share=arm, rep=k // len(ARMS), wall=p["wall"], pf=p["secs"],
               ptok=p["ptok"], cached=p["cached"], comp=comp, rows=rows, waiting=after["waiting"],
               gen=in_window, fill_gen=in_window - comp, agg=round(in_window / p["wall"], 2),
               fill_tps=round((in_window - comp) / p["wall"], 2), ok=rows >= MIN_ROWS)
    log(rec)
    samples[arm].append(rec)
    deep.append({"role": "assistant", "content": dp["choices"][0]["message"]["content"][:200]})
    time.sleep(GAP)

set_share(0)
print("SWEEP-SUMMARY", flush=True)
for arm in ARMS:
    good = [r for r in samples[arm] if r["ok"]] or samples[arm]
    if not good:
        continue
    print(f"  share {arm:>3}  n={len(good)}"
          f"  probe_wall_med={ST.median(r['wall'] for r in good):7.2f}"
          f"  pf_med={ST.median(r['pf'] for r in good):7.2f}"
          f"  agg_med={ST.median(r['agg'] for r in good):7.2f}"
          f"  fill_tps_med={ST.median(r['fill_tps'] for r in good):7.2f}"
          f"  rows={sorted(r['rows'] for r in good)}", flush=True)
for t in threads:
    t.join(timeout=3600)
print("SHARESWEEP-DONE", flush=True)
