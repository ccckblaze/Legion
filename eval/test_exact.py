"""Offline check of exact(): no lane, no GPU, no API - a synthetic tokenizer stands in for the engine.

Run it whenever the calibration loop changes; it is what caught the two failure modes in AC922 #435.9
(the dead zone that re-posted one prompt forever, and the refused-padding bracket that got thrown away).
Seven named shapes cover the measured facts - a FILL costs 24.006 tokens here, an ONE costs ~2.05,
padding can be inert, the window can refuse anything past its cap, and the count can jitter by +-1 -
and a randomized sweep over those shapes checks the loop's contract: it must always return a payload,
must never exceed a cap the engine refused, must leave gen usable, and must not stop while a single
legal move would still have brought it closer.
"""
import importlib.util, os, random, sys, types

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fw", os.path.join(HERE, "fullwindow.py"))
fw = importlib.util.module_from_spec(spec)
sys.modules["fw"] = fw
sys.argv = ["fullwindow.py", "none"]
spec.loader.exec_module(fw)

CALLS = [0]
def make_tokenizer(overhead, per_fill, per_one, cap=None, jitter=0):
    def post(text, gen):
        CALLS[0] += 1
        nfill = text.count(fw.FILL)
        none = len(text) // 2 - nfill * len(fw.FILL) // 2          # ONE is 2 chars
        ptok = overhead + nfill * per_fill + none * per_one
        if jitter:
            ptok += random.choice([-jitter, 0, jitter])
        if cap is not None and ptok > cap:
            return {"ok": False, "http": 400, "ptok": None, "ctok": None, "finish": "http-400",
                    "ttft": None, "tg": None, "span": 0.0}
        return {"ok": True, "http": None, "ptok": int(round(ptok)), "ctok": gen,
                "finish": "length", "ttft": 1.0, "tg": 30.0, "pp": 1200.0, "acc": 0.7,
                "cached": None, "cold": None, "span": 1.0}
    return post

TARGET = 261888
cases = {
    "engine-exact-shape": dict(overhead=72, per_fill=24.006, per_one=2.045),
    "odd-gap": dict(overhead=73, per_fill=24.006, per_one=2.05),
    "one-is-really-one": dict(overhead=72, per_fill=24.0, per_one=1.0),
    "one-costs-three": dict(overhead=72, per_fill=24.0, per_one=3.0),
    "no-padding-cost": dict(overhead=72, per_fill=24.0, per_one=0.0),
    "rejects-past-window": dict(overhead=72, per_fill=24.006, per_one=2.045, cap=262144 - 1),
    "jitter-pm-1": dict(overhead=72, per_fill=24.006, per_one=2.045, jitter=1),
}
bad = 0
for name, kw in cases.items():
    CALLS[0] = 0
    fw.post = make_tokenizer(**kw)
    text, r = fw.exact(TARGET, "Stream 0 of 4 marker. ", 1)
    if text is None:
        print("FAIL %-22s rejected after %d posts: %s" % (name, CALLS[0], r.get("finish"))); bad += 1; continue
    gap = TARGET - r["ptok"]
    gen = 262144 - r["ptok"]
    tag = "ok " if abs(gap) <= fw.TOL and gen >= 64 else "BAD"
    if tag == "BAD": bad += 1
    print("%s %-22s ptok=%d gap=%+d gen=%d posts=%d" % (tag, name, r["ptok"], gap, gen, CALLS[0]))
print("named cases:", "ALL-CONVERGED" if not bad else "%d outside tolerance" % bad)

# --- randomized sweep: judge the loop against a brute-force oracle.
# The synthetic tokenizer is closed-form, so "could any payload have been closer?" is decidable rather
# than argued: enumerate (units, pad) and ask for the reachable value nearest the target.  That retires
# every hand-waved exemption - a cap below the target, inert padding, a coarse step - because the oracle
# sees all of them.  Jitter is a +-1 measurement, so the loop gets 2 tokens of grace.
def oracle(overhead, per_fill, per_one, cap=None, pad_cap=None):
    pad_cap = fw.PAD_CAP if pad_cap is None else pad_cap
    limit = TARGET if cap is None else min(TARGET, cap)
    best_v, best_d = None, None
    u_center = max(1.0, (limit - overhead) / per_fill)
    for u in range(max(1, int(u_center) - 8), int(u_center) + 9):
        for p in range(pad_cap + 1):
            v = int(round(overhead + u * per_fill + p * per_one))
            if v > limit:
                break
            d = abs(TARGET - v)
            if best_d is None or d < best_d:
                best_v, best_d = v, d
    return best_v, best_d

def sweep(n=600, seed=20261130):
    rng = random.Random(seed)
    worst_gap = worst_posts = 0
    nulls = missed = over_posts = illegal = short_gen = 0
    for _ in range(n):
        overhead = rng.uniform(0, 120)
        per_fill = rng.uniform(22.0, 26.0)
        per_one = rng.choice([0.0, 0.9, 1.0, 2.0, 2.045, 3.1])
        jitter = rng.choice([0, 0, 1])
        cap = rng.choice([None, None, TARGET + rng.randint(-40, 400)])
        CALLS[0] = 0
        fw.post = make_tokenizer(overhead, per_fill, per_one, cap, jitter)
        text, r = fw.exact(TARGET, "Stream %d of %d marker zz%d. " % (rng.randint(0, 5), 6, rng.randint(0, 99)), 1)
        worst_posts = max(worst_posts, CALLS[0])
        if CALLS[0] >= 24:
            over_posts += 1
        if text is None:
            nulls += 1
            continue
        gap = abs(TARGET - r["ptok"])
        worst_gap = max(worst_gap, gap)
        ov, od = oracle(overhead, per_fill, per_one, cap)   # diagnostic only: how close was provably possible
        # The loop's contract, in the order the fixture depends on it:
        #   * it never fabricates a size the engine refused, and never returns nothing once something fit;
        #   * run() derives gen from the measured prompt, so gen stays usable (>= 64 tokens);
        #   * inside tolerance it is exact enough; outside tolerance it may only stop where it cannot grow
        #     any further - which, when the window cap sits below the target, means "one more filler would
        #     cross the cap".  A cap-bound answer is correct, not a miss.
        if cap is not None and r["ptok"] > cap:
            illegal += 1
            print("   ILLEGAL ptok=%d > cap=%d" % (r["ptok"], cap))
        if 262144 - r["ptok"] < 64:
            short_gen += 1
            print("   SHORTGEN ptok=%d gen=%d" % (r["ptok"], 262144 - r["ptok"]))
        # No single legal move closes the rest: the loop's finest levers are one filler or one pad, and
        # the gap left is smaller than both.  The loop establishes this by probing units+1 and being
        # refused there, so this is the reachable edge, not a stop it chose early.
        cap_binds = (cap is not None and cap < TARGET
                     and cap - r["ptok"] <= per_fill + max(1.0, per_one) + 2)
        if gap > fw.TOL and not cap_binds and ov is not None and gap > od + max(1.0, per_one) + 2:
            missed += 1
            print("   MISSED overhead=%.2f per_fill=%.3f per_one=%.3f jitter=%d cap=%s ptok=%d gap=%d od=%s"
                  % (overhead, per_fill, per_one, jitter, cap, r["ptok"], gap, od))
    print("sweep n=%d nulls=%d illegal=%d short-gen=%d misses=%d worst_gap=%d worst_posts=%d budget-bound=%d"
          % (n, nulls, illegal, short_gen, missed, worst_gap, worst_posts, over_posts))
    return nulls, illegal, short_gen, missed

nulls, illegal, short_gen, missed = sweep()
if nulls or illegal or short_gen or missed:
    print("RESULT: SWEEP-FAILED"); sys.exit(1)
print("RESULT: SWEEP-OK")
