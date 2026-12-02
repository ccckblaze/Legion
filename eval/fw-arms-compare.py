#!/usr/bin/env python3
"""Compare warm full-window ladder arms on the numbers that actually separate them.

Reads the per-arm artifacts that eval/fw-ladder.sh leaves in the lane directory:
  <ARM>.ladder.jsonl  one row per storm (agg / ratio / wall / tg_all / ptok_all / errs)
  <ARM>.log           the boot's engine log (queue_ms, the revive ledger, cache reuse)

The ladder's own summary prints only the n=4 aggregate and wall; this adds the three readings
that decide an arm: the single-stream control (it must not move, or the arm changed the window
rather than the scheduling), the deep-request queue distribution (storm shaping shows up there
before it shows up in the aggregate), and how much of each boot's prompt work was cold (an arm
that "wins" while its corpus went cold is not an arm, it is a cache miss).
"""
import glob
import json
import os
import re
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import overlap as OV
except ImportError:
    OV = None

DEEP = 200_000
REQ = re.compile(r"request done .*?prompt_tokens=(\d+).*?cached_tokens=(\d+).*?queue_ms=([\d.]+)")
UP = re.compile(r"hydrate upload .*?blocks=(\d+).*?mb=([\d.]+).*?upload_ms=([\d.]+)")


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else float("nan")


def pct(xs, p):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
    return xs[k]


def arm_rows(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def window_stats(path, gap=3.0, min_rows=2):
    """Engine-side readings per storm, cut on idle holes in the decode timeline.

    `overlap.parse` builds each storm from the engine's own timestamps, so these are the engine's
    numbers and not the harness's. Three come out. `ov` over the row count is the fraction of the
    storm every row spent co-decoding (1.0 = full overlap, so the remaining loss is entry). `win`
    is tokens over the storm's decode wall = what the window itself is worth. `q` is the mean
    queue_ms a queued row waited before its first token, which is the difference between `win` and
    the ladder's `agg4`: the aggregate the harness reports is the window rate multiplied by the
    share of a row's lifetime it actually spent decoding. When agg4 is flat across arms but `win`
    is not, an arm moved the window; when `q` is what moves, an arm moved entry.
    """
    if OV is None or not os.path.exists(path):
        return []
    out = []
    for burst in OV.parse(path, 200_000.0, 8.0, gap):
        if len(burst) < min_rows:
            continue
        wall = (max(r["end"] for r in burst) - min(r["start"] for r in burst)).total_seconds()
        if wall <= 0:
            continue
        out.append({"n": len(burst), "ov": OV.concurrency(burst) / wall,
                    "win": sum(r["ctok"] for r in burst) / wall,
                    "q": sum(r["queue"] for r in burst) / len(burst)})
    return out


def log_stats(path):
    out = {"queue_deep": [], "queue_all": [], "cold": 0, "warm": 0,
           "up_blocks": 0, "up_mb": 0.0, "up_ms": 0.0, "tg_deep": []}
    if not os.path.exists(path):
        return out
    for line in open(path, errors="replace"):
        if "request done" in line:
            m = REQ.search(line)
            if not m:
                continue
            ptok, cached, q = float(m.group(1)), float(m.group(2)), float(m.group(3))
            out["queue_all"].append(q)
            if ptok >= DEEP:
                out["queue_deep"].append(q)
                if cached < 0.5 * ptok:
                    out["cold"] += 1
                else:
                    out["warm"] += 1
                d = re.search(r"decode_tok_s=([\d.]+)", line)
                if d:
                    out["tg_deep"].append(float(d.group(1)))
        elif "hydrate upload" in line:
            m = UP.search(line)
            if m:
                out["up_blocks"] += int(m.group(1))
                out["up_mb"] += float(m.group(2))
                out["up_ms"] += float(m.group(3))
    return out


def main(d, names):
    print("%-11s %6s %6s %6s %5s %5s %6s %6s | %6s %6s %6s | %5s %5s | %7s %7s %7s | %5s" % (
        "arm", "agg4", "wall4", "ratio", "rows", "ov/n", "win", "entry", "tg_lo", "tg_md",
        "tg_hi", "cold", "warm", "q_p50", "q_p90", "q_max", "upl_s"))
    for name in names:
        jp = os.path.join(d, name + ".ladder.jsonl")
        if not os.path.exists(jp):
            continue
        rows = arm_rows(jp)
        n4 = [r for r in rows if r.get("n") == 4]
        n1 = [r for r in rows if r.get("n") == 1]
        tg = [t for r in n4 for t in r.get("tg_all", [])]
        s1 = [t for r in n1 for t in r.get("tg_all", [])]
        ls = log_stats(os.path.join(d, name + ".log"))
        errs = sum(r.get("errs", 0) for r in rows)
        win = window_stats(os.path.join(d, name + ".log"))
        ov_s = med([w["ov"] / w["n"] for w in win]) if win else float("nan")
        win_agg = med([w["win"] for w in win]) if win else float("nan")
        entry = med([w["q"] for w in win]) if win else float("nan")
        # Rows in the window on average: the summed decode seconds of a storm's rows over the
        # storm's own wall. 4 is full overlap (every row co-decodes); 1 is a queue of solo rows.
        # It separates "the window is slow" from "the rows never share a window", which the
        # aggregate alone cannot (a 39 tok/s storm is 1.9 rows at 21 or 4 rows at 10).
        # `rows` is that reading off the client's wall, which includes building and tokenising a
        # 261K prompt; `ov/n` and `win` are the same reading off the engine's timestamps.
        ov = []
        for r in n4:
            gen = r.get("gen") or 256
            tg = r.get("tg_all") or []
            if tg and r.get("wall"):
                ov.append(sum(gen / t for t in tg) / r["wall"])
        print("%-11s %6.2f %6.1f %6.2f %5.2f %5.2f %6.1f %6.2f | %6.2f %6.2f %6.2f | %5d %5d | %7.1f %7.1f %7.1f | %5.1f%s" % (
            name, med([r["agg"] for r in n4]), med([r["wall"] for r in n4]),
            med([r.get("ratio", 0) for r in n4]), med(ov), ov_s, win_agg, entry,
            min(tg) if tg else float("nan"), med(tg), max(tg) if tg else float("nan"),
            ls["cold"], ls["warm"],
            pct(ls["queue_deep"], 0.5), pct(ls["queue_deep"], 0.9),
            max(ls["queue_deep"]) if ls["queue_deep"] else float("nan"),
            ls["up_ms"] / 1000.0,
            ("  ERRS=%d" % errs) if errs else ("" if not s1 else
                                               "  x1=%.1f" % med(s1))))
    return 0


if __name__ == "__main__":
    base = sys.argv[1]
    names = sys.argv[2:] or [os.path.basename(p).split(".")[0]
                             for p in sorted(glob.glob(os.path.join(base, "*.ladder.jsonl")))]
    sys.exit(main(base, names))
