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
  for every repeat, the arms in a rotated order (so no arm always pays the freshest cache): write
  the share to the sweep file, then run SW_PROBES warm turns (+SW_ADD tokens each) back to back on
  the deep conversation, and read `engine.generated_tokens` at both ends of the block.

The work per arm is fixed at SW_PROBES turns, never at "one turn measured inside its own window".
A share buys rounds for the decoding rows by holding the prompt-bearing one, so a probe's wall is
the thing being priced: dividing a window's tokens by that window's length would score the arm that
stalled longest as the busiest one (in the smoke it read 42.7 vs 29.2 tok/s for 90 over 0, while
both fillers still needed the same 43.7 s to finish their 900 tokens - nothing was earned, only
moved). A block of equal work makes tokens/block-wall a rate rather than an artefact, and the
probe's own wall is reported beside it as the price a user pays.

Per arm: block wall and tokens/s, per-probe wall and prefill seconds (the latency a user feels),
and the rows decoding inside the block - an arm measured at another row count is not the same arm,
so `ok` gates it.

env: LB_URL, LB_API_KEY, LB_MODEL, SW_SHARE_FILE, SW_ARMS, SW_REPEATS, SW_FILLERS,
     SW_FILL_TOKENS, SW_PROBES, SW_CHARS, SW_ADD, SW_GAP, SW_SETTLE, SW_MIN_ROWS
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
# Fillers are re-issued until the sweep is over (see `filler`), so this only sets how often they
# come back for a new short prefill - a filler that ends mid-ladder changes the shape being measured.
FILL_TOKENS = int(os.environ.get("SW_FILL_TOKENS", "4000"))
# Wall budget for the whole fixture: the sweep is the point, and a lane that has to be handed back
# is worth more than the last arm's second repeat. Overrun prints `SWEEP-TIMEOUT`.
SWEEP_SECONDS = float(os.environ.get("SWEEP_SECONDS", "900"))
STOP = threading.Event()
ADD = int(os.environ.get("SW_ADD", "1200"))
PROBES = int(os.environ.get("SW_PROBES", "2"))
GAP = float(os.environ.get("SW_GAP", "6"))
SETTLE = float(os.environ.get("SW_SETTLE", "8"))
MIN_ROWS = int(os.environ.get("SW_MIN_ROWS", str(FILLERS)))
ARMS = [int(a) for a in os.environ.get("SW_ARMS", "90 45 0").split()]
REPEATS = int(os.environ.get("SW_REPEATS", "2"))
SFILE = os.environ.get("SW_SHARE_FILE", "/tmp/legion-wall-share")
SALT = secrets.token_hex(6)
T0 = time.time()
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
                # Legion reports its own timings next to the completion, not inside `usage`;
                # `prompt_ms` is admission-to-first-token, which is the stretch being priced.
                secs=float((d.get("timings") or {}).get("prompt_ms") or 0) / 1000.0,
                queue=float((d.get("timings") or {}).get("queue_ms") or 0) / 1000.0), d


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
    """Row `i` of the background: keep one row decoding until the sweep says done.

    A short fresh conversation each pass rather than one long one, because the quantity of interest
    is how many rows sit in the window beside the prompt-bearing one, not how deep they are - and a
    generation that runs out mid-ladder would quietly price the last arms at a smaller shape.
    """
    while not STOP.is_set():
        lo = i * 100_000 + 1 + int(time.time()) % 1000 * 100_000
        msgs = [{"role": "user", "content": f"[ss {SALT} f{i}] Write every integer from {lo} upward, "
                                            f"one per line, with no commentary, no blanks and no "
                                            f"stopping. Continue the sequence as far as you can."}]
        try:
            r, _ = post(msgs, FILL_TOKENS)
        except Exception as e:                       # a lane that dies must not hang the ladder
            log(dict(tag=f"fill{i}", error=f"{type(e).__name__}: {e}"[:160]))
            return
        r.update(tag=f"fill{i}", start=r["t0"], t=round(time.time() - T0, 1),
                 tps=round((r["comp"] or 0) / max(1e-6, r["wall"]), 2))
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
samples = {a: [] for a in ARMS}
timed_out = False
for rep in range(REPEATS):
    if timed_out:
        break
    for j, arm in enumerate(ARMS[rep % len(ARMS):] + ARMS[:rep % len(ARMS)]):
        if time.time() - T0 > SWEEP_SECONDS:
            print(f"SWEEP-TIMEOUT after {SWEEP_SECONDS:.0f} s", flush=True)
            timed_out = True
            break
        set_share(arm)
        time.sleep(1.5)  # past the step that was in flight when the file changed
        rows0 = stats()
        t0 = time.time()
        probe = []
        for k in range(PROBES):
            add = "".join(f"note {rep}.{j}.{k}.{i}: valve {i*13%61} held at {i*3%41} kPa. "
                          for i in range(ADD // 52 + 1))
            deep.append({"role": "user", "content": f"{add}Which valve number is highest?"})
            before = stats()
            p, dp = post(deep, 64)
            after = stats()
            comp = p["comp"] or 0
            in_window = after["gen"] - before["gen"]
            probe.append(dict(tag=f"probe{rep}.{j}.{k}", share=arm, rep=rep, wall=p["wall"],
                              pf=p["secs"], queue=p["queue"], ptok=p["ptok"], cached=p["cached"],
                              comp=comp, rows=before["decoding"] or 0, waiting=after["waiting"],
                              gen=in_window, fill_gen=in_window - comp,
                              agg=round(in_window / p["wall"], 2),
                              fill_tps=round((in_window - comp) / p["wall"], 2)))
            deep.append({"role": "assistant", "content": dp["choices"][0]["message"]["content"][:200]})
            time.sleep(GAP)
        block = round(time.time() - t0, 3)
        after = stats()
        # Equal work per arm: PROBES turns of the same shape, so this is a rate and not a window.
        rec = dict(tag=f"block{rep}.{arm}", share=arm, rep=rep, block=block, probes=PROBES,
                   gen=after["gen"] - rows0["gen"],
                   tput=round((after["gen"] - rows0["gen"]) / block, 2),
                   probe_wall=round(ST.median(p["wall"] for p in probe), 3),
                   probe_pf=round(ST.median(p["pf"] for p in probe), 3),
                   rows=min(p["rows"] for p in probe), waiting=after["waiting"],
                   ok=min(p["rows"] for p in probe) >= MIN_ROWS)
        for p in probe:
            log(p)
        log(rec)
        samples[arm].append(rec)
        time.sleep(GAP)

set_share(0)
STOP.set()
print("SWEEP-SUMMARY", flush=True)
for arm in ARMS:
    good = [r for r in samples[arm] if r["ok"]] or samples[arm]
    if not good:
        continue
    print(f"  share {arm:>3}  n={len(good)}  block_med={ST.median(r['block'] for r in good):7.2f}"
          f"  tput_med={ST.median(r['tput'] for r in good):6.2f}"
          f"  probe_wall_med={ST.median(r['probe_wall'] for r in good):7.2f}"
          f"  probe_pf_med={ST.median(r['probe_pf'] for r in good):7.2f}"
          f"  rows={sorted(r['rows'] for r in good)}", flush=True)
for t in threads:
    t.join(timeout=3600)
print("SHARESWEEP-DONE", flush=True)
