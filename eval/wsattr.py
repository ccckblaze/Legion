"""Attribute a warmslow run's turns to the engine's prompt-bearing steps.

Answers the one question the production log could not (docs/ac922-agent-storm-floor.md): during a
warm turn's `prefill_seconds`, is the row getting a chunk at every step, a chunk every *many*
steps, or none at all? Reads the fixture's JSONL (each turn carries its wall-clock window as UTC
ISO `t0`/`t1`) and a boot log recorded with `LEGION_DEBUG_STEP_TIMING=2`, then prints, per turn:
how many prompt-bearing steps fell in its window, the chunk sizes those steps carried, the biggest
of them, and how many steps carried a chunk of the turn's own order of magnitude.

usage: python3.11 wsattr.py <turns.jsonl> <boot.log> [newtok-order-of-magnitude]
"""
import json
import re
import sys
import time

CHUNK = re.compile(r"chunk_tokens=\[([0-9,\s]+)\]")
STEP = re.compile(r"step=(\d+)")
GROUPS = re.compile(r"groups=(\d+)")
DECROW = re.compile(r"decode_rows=(\d+)")
MS = re.compile(r"step_ms=([0-9.]+)")
GB = re.compile(r"model_gb=([0-9.]+)")


def epoch(s):
    return time.mktime(time.strptime(s, "%Y-%m-%dT%H:%M:%S"))


def steps(path):
    out = []
    for ln in open(path, errors="ignore"):
        if "step timing" not in ln or "chunk_tokens" not in ln:
            continue
        c = CHUNK.search(ln)
        if not c:
            continue
        nums = [int(x) for x in re.findall(r"\d+", c.group(1))]
        if not nums:
            continue
        ts = time.mktime(time.strptime(ln[:19], "%Y-%m-%dT%H:%M:%S"))
        g = GROUPS.search(ln)
        d = DECROW.search(ln)
        ms = MS.search(ln)
        gb = GB.search(ln)
        st = STEP.search(ln)
        out.append(dict(t=ts, n=nums, groups=int(g.group(1)) if g else 0,
                        rows=int(d.group(1)) if d else 0,
                        ms=float(ms.group(1)) if ms else 0.0,
                        gb=float(gb.group(1)) if gb else 0.0,
                        step=int(st.group(1)) if st else -1, prompt="step timing " in ln))
    return out


def main():
    turns = [json.loads(l) for l in open(sys.argv[1]) if l.strip().startswith("{")]
    sl = steps(sys.argv[2])
    small = int(sys.argv[3]) if len(sys.argv) > 3 else 512
    print("prompt-bearing steps in log: %d (decode-only lines excluded)" % len(sl))
    if sl:
        tot = sum(s["ms"] for s in sl) / 1e3
        print("their summed step_ms: %.1f s; mean %.0f ms; mean chunk total %.0f tok; mean model_gb %.0f"
              % (tot, tot * 1e3 / len(sl), sum(sum(s["n"]) for s in sl) / len(sl),
                 sum(s["gb"] for s in sl) / len(sl)))
    print()
    print("%-8s %6s %6s %8s %7s %6s %6s  %s" %
          ("turn", "wall", "pf_s", "steps", "maxchk", "<=%d" % small, "gb/step", "chunks (first 8)"))
    for tr in turns:
        t0, t1 = epoch(tr["t0"]), epoch(tr["t1"]) + 1
        w = [s for s in sl if t0 <= s["t"] <= t1]
        mx = max((max(s["n"]) for s in w), default=0)
        nsmall = sum(1 for s in w if min(s["n"]) <= small)
        pf = tr.get("prefill_seconds") or 0
        if isinstance(pf, str):
            pf = float(pf)
        print("%-8s %6.2f %8.2f %7d %8d %6d %8.0f  %s" % (
            tr["turn"], tr["wall"], pf, len(w), mx, nsmall,
            (sum(s["gb"] for s in w) / len(w)) if w else 0,
            [s["n"] for s in w[:8]]))


main()
