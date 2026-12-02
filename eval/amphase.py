"""Split an engine log by the agentmix phase boundaries and bill each phase separately.

The harness answers "how fast did the band move"; this answers "what was the engine doing
while it moved": whether rounds were pipelined at all, how many rows each step carried, and
what the submit/round split was.  Phase boundaries come from the harness JSON's `unix` pairs.

usage: amphase.py LOG AM.out [AM.out ...]
"""
import collections
import json
import re
import statistics as st
import sys

TS = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\.(\d+)Z")
KV = re.compile(r"([a-z_0-9]+)=([A-Za-z0-9_.:+-]+)")


def epoch(line):
    m = TS.match(line)
    if not m:
        return None
    import calendar
    y, mo, d, h, mi, s, frac = m.groups()
    return calendar.timegm((int(y), int(mo), int(d), int(h), int(mi), int(s), 0, 0, 0)) + float("0." + frac)


def kv(line):
    return {k: v for k, v in KV.findall(line)}


def num(d, k):
    try:
        return float(d[k])
    except (KeyError, ValueError):
        return None


med = lambda a: (st.median(a) if a else float("nan"))

log = sys.argv[1]
lines = []
for ln in open(log, errors="ignore"):
    t = epoch(ln)
    if t is None:
        continue
    if "piped round timing" in ln or "step timing" in ln or "request done" in ln:
        lines.append((t, ln))

for path in sys.argv[2:]:
    rep = json.load(open(path))
    print("== %s  cfg=%s kinds=%s" % (path, rep.get("cfg"), rep.get("kinds")))
    for w in rep["windows"]:
        a, b = w["unix"]
        ph = [(t, ln) for (t, ln) in lines if a <= t < b]
        piped = [kv(ln) for (t, ln) in ph if "piped round timing" in ln]
        dsteps = [kv(ln) for (t, ln) in ph if "decode step timing" in ln]
        mixed = [kv(ln) for (t, ln) in ph if " step timing" in ln and "decode step timing" not in ln]
        done = [kv(ln) for (t, ln) in ph if "request done" in ln]
        print(" [%s %.0f-%.0f] agg=%.1f per_stream=%s" % (
            w["phase"], a % 100000, b % 100000, w["agg_tok_s"], w["per_stream"]))
        print("   piped=%d  decode_steps=%d  mixed_steps=%d  done=%d" % (
            len(piped), len(dsteps), len(mixed), len(done)))
        if piped:
            print("   round_ms med=%.2f  submit_ms med=%.2f  wait med=%.2f  batch=%s in_flight=%s" % (
                med([num(r, "round_ms") for r in piped if num(r, "round_ms")]),
                med([num(r, "submit_ms") for r in piped if num(r, "submit_ms")]),
                med([num(r, "wait_ms") for r in piped if num(r, "wait_ms")]),
                dict(sorted(collections.Counter(int(num(r, "batch") or -1) for r in piped).items())),
                dict(sorted(collections.Counter(int(num(r, "in_flight") or -1) for r in piped).items()))))
        if dsteps:
            print("   decode-step rows=%s  step_ms med=%.2f" % (
                dict(sorted(collections.Counter(int(num(r, "rows") or -1) for r in dsteps).items())),
                med([num(r, "step_ms") for r in dsteps if num(r, "step_ms")])))
        if mixed:
            print("   mixed-step rows=%s  step_ms med=%.2f  chunks=%s" % (
                dict(sorted(collections.Counter(int(num(r, "rows") or -1) for r in mixed).items())),
                med([num(r, "step_ms") for r in mixed if num(r, "step_ms")]),
                dict(sorted(collections.Counter(int(num(r, "chunks") or -1) for r in mixed).items()))))
        if done:
            print("   completions: %s" % [[d.get("completion_tokens"), d.get("decode_tok_s")] for d in done[:4]])
    print("")
