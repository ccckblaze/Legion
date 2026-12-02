"""Bill an agentmix run from the sampler's own phase counters.

`/v1/stats` carries `engine.decode` and `engine.prefill` as model_bytes phase records, each with
`seconds` and `steps`.  Differenced per sample and summed per window, that is the engine's own
statement of where the wall went - which the sampled `step timing` lines cannot give back, and
which is the whole question when a prefill arrival costs a decoding band most of its rate.

usage: ambill.py AM.out SAMPLES.csv
"""
import csv
import json
import re
import sys


def load(path):
    rows = []
    for r in csv.DictReader(open(path, errors="ignore")):
        if r.get("gpu") in (None, ""):
            continue
        try:
            rows.append(r)
        except Exception:
            pass
    return rows


def f(r, k):
    try:
        return float(r.get(k) or 0.0)
    except ValueError:
        return 0.0


def i(r, k):
    try:
        return int(float(r.get(k) or 0))
    except ValueError:
        return 0


def gib(x):
    return x / (1024.0 ** 3)


out_path, samples_path = sys.argv[1], sys.argv[2]
rep = json.load(open(out_path)) if not re.search(r"\.csv$", out_path) else None
if rep is None:
    txt = open(out_path, errors="ignore").read()
    rep = json.loads(re.search(r"\{.*\}", txt, re.S).group(0))
rows = load(samples_path)
# The sampler's `t` is the tick's wall delta, so rebuild the clock by summing `wall`.  One GPU's
# series carries the engine-global phase counters; take any single one of them.
g0 = sorted({r["gpu"] for r in rows})[0] if rows else None
ser = []
clock = 0.0
seen = set()
for r in rows:
    if r["gpu"] != g0:
        continue
    clock += f(r, "wall")
    r = dict(r)
    r["tc"] = clock
    ser.append(r)
print("samples=%s gpu=%s span=%.0fs" % (samples_path, g0, clock))
print("%-9s %7s %8s %8s %9s %8s %9s %8s %9s %8s" % (
    "phase", "wall_s", "dec_s", "dec_st", "pf_s", "pf_st", "pf_tok_s", "exp_GiB", "pf_pct", "gen"))
for w in rep["windows"]:
    a, b = w["t"]
    ph = [r for r in ser if a <= r["tc"] < b]
    if not ph:
        print("%-9s  (no samples)" % w["phase"])
        continue
    wall = sum(f(r, "wall") for r in ph)
    ds = sum(f(r, "dec_s") for r in ph)
    dst = sum(i(r, "dec_steps") for r in ph)
    ps = sum(f(r, "pf_s") for r in ph)
    pst = sum(i(r, "pf_steps") for r in ph)
    pftok = sum(int(float(r.get("prompt") or 0)) for r in ph)
    pftok = int(f(ph[-1], "prompt") - f(ph[0], "prompt"))
    exp = gib(sum(f(r, "dev_gb") for r in ph))
    dexp = gib(sum(f(r, "dec_exp") for r in ph))
    pexp = gib(sum(f(r, "pf_exp") for r in ph))
    gen = int(f(ph[-1], "gen") - f(ph[0], "gen"))
    busy = ds + ps
    print("%-9s %7.1f %8.2f %8d %9.2f %8d %9.0f %8.1f %7.1f%% %8d" % (
        w["phase"], wall, ds, dst, ps, pst, (pftok / wall if wall else 0),
        exp, (100.0 * ps / busy if busy else 0.0), gen))
    print("          experts: decode %.0f GiB (%.2f GiB/step)  prompt %.0f GiB (%.2f GiB/step)" % (
        dexp, (dexp / dst if dst else 0.0), pexp, (pexp / pst if pst else 0.0)))
    if dst and pst:
        print("          per decode step %.2f ms   per prompt step %.2f ms   tokens/prompt-step %.0f"
              "   band tok/s=%.1f (harness %.1f)" % (
                  1000.0 * ds / dst, 1000.0 * ps / pst, (pftok / pst if pst else 0.0),
                  (gen / wall if wall else 0), w["agg_tok_s"]))
