"""Price the decode-wall budget against the log of a real boot: warm turns, s per new token.

A warm agent turn re-sends a long conversation whose blocks are all cached, so the prompt has a few
hundred new tokens to prefill and its wall should be near the cost of a couple of steps. The
share>0 grant fires exactly when a prompt is in flight while other rows are decoding, and it buys
those rows up to share/(100-share) times the step's own wall, so the warm turn pays it as a
multiplier on its own prefill.

Reads `request done` lines, reconstructs when each request was in flight (`t_end - seconds`), and
buckets by the rows that were decoding during the turn's prefill. Reports seconds per new token
(new = prompt - cached), which is the stretch independent of how much work the prompt really had.

    python3.11 warmstretch.py /data/work/legion/logs/legion-4-....log [max_new]
"""
import re
import statistics as ST
import sys

LOG = sys.argv[1]
MAX_NEW = int(sys.argv[2]) if len(sys.argv) > 2 else 4096
TS = re.compile(r"(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)\.(\d+)Z")


def stamp(line):
    m = TS.match(line)
    if not m:
        return None
    g = [int(x) for x in m.groups()[:6]]
    return __import__("datetime").datetime(*g, tzinfo=__import__("datetime").timezone.utc).timestamp() \
        + float("0." + m.group(7))


reqs = []
for line in open(LOG, errors="ignore"):
    t = stamp(line)
    if t is None or "request done" not in line:
        continue
    m = dict(re.findall(r"(\w+)=([^\s]+)", line))
    try:
        secs = float(m["seconds"])
        pf = float(m["prefill_seconds"])
        prompt = int(m["prompt_tokens"])
        cached = int(m.get("cached_tokens", "0") or 0)
    except (KeyError, ValueError):
        continue
    reqs.append(dict(end=t, start=t - secs, pf=pf, secs=secs, prompt=prompt, cached=cached,
                     new=prompt - cached, comp=int(m.get("completion_tokens", "0") or 0)))

if not reqs:
    raise SystemExit("no request-done lines")

warm = [r for r in reqs if r["new"] > 0 and r["new"] <= MAX_NEW and r["prompt"] and
        r["cached"] / r["prompt"] >= 0.9]
for r in reqs:
    r["co"] = sum(1 for o in reqs if o is not r and o["start"] < r["start"] + r["pf"]
                  and o["end"] > r["start"])

print(f"{len(reqs)} requests, {len(warm)} warm turns (>=90 % cached, <= {MAX_NEW} new tokens)")
print(f"{'co-rows':>8} {'n':>5} {'pf_med_s':>9} {'s/new_tok_med':>14} {'pf>10s':>7} {'pf>60s':>7}")
for bucket in [(0, 0), (1, 1), (2, 2), (3, 99)]:
    lo, hi = bucket
    sel = [r for r in warm if lo <= r["co"] <= hi]
    if not sel:
        continue
    per = [r["pf"] / r["new"] for r in sel]
    label = str(lo) if lo == hi else f"{lo}+"
    print(f"{label:>8} {len(sel):>5} {ST.median(r['pf'] for r in sel):>9.2f}"
          f" {ST.median(per):>14.4f} {sum(1 for r in sel if r['pf'] > 10):>7}"
          f" {sum(1 for r in sel if r['pf'] > 60):>7}")
cold = [r for r in reqs if r["new"] > MAX_NEW]
if cold:
    per = [r["pf"] / r["new"] for r in cold]
    print(f"cold/large-prefill (> {MAX_NEW} new): n={len(cold)}"
          f" pf_med={ST.median(r['pf'] for r in cold):.1f} s/new_tok_med={ST.median(per):.4f}")

# What the grant costs the boot: charge every crowded turn at the uncrowded rate and read off the
# difference. A crude linear model of prefill (s per new token), so it is a lower bound wherever a
# crowded turn also met a genuinely colder prompt - the sweep is the causal version of this number.
free = [r for r in warm if r["co"] == 0]
paid = [r for r in warm if r["co"] >= 1]
if free and paid:
    rate0 = ST.median(r["pf"] / r["new"] for r in free)
    spent = sum(r["pf"] for r in paid)
    modelled = sum(r["new"] * rate0 for r in paid)
    excess = [max(0.0, r["pf"] - r["new"] * rate0) for r in paid]
    span = max(r["end"] for r in reqs) - min(r["start"] for r in reqs)
    # Two denominators: request-seconds (what users waited) and machine-seconds (what the engine
    # could not spend elsewhere). Crowded prefills overlap, so the second is the union of their
    # intervals clipped to the excess, never the sum - the sum double-counts shared wall.
    iv = sorted((r["start"], r["start"] + r["pf"]) for r in paid)
    union = 0.0
    cur = None
    for a, b in iv:
        if cur is None:
            cur = [a, b]
        elif a <= cur[1]:
            cur[1] = max(cur[1], b)
        else:
            union += cur[1] - cur[0]
            cur = [a, b]
    if cur:
        union += cur[1] - cur[0]
    print(f"crowded warm turns (co>=1): n={len(paid)} spent {spent:.0f} request-seconds of prefill,"
          f" {modelled:.0f} s at the uncrowded rate ({rate0:.4f} s/new tok),"
          f" uncrowded median {ST.median(r['pf'] for r in free):.2f} s")
    print(f"  excess = {sum(excess):.0f} request-seconds; those turns occupy {union:.0f} s of machine"
          f" wall = {union / span * 100:.1f} % of the {span / 60:.1f} min boot"
          f" (upper bound on the reclaimable wall: {min(sum(excess), union):.0f} s)")
