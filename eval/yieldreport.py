#!/usr/bin/env python3
"""Did a cold prompt cost the streams that were already decoding? (AC922 #459.28, ticket 12b.)

`storm-yield.sh` fires N warm streams, waits, then fires one cold stream at the same depth. This
reads the engine log for that run and prices the insertion:

  ready streams - `request done` lines carrying `decode_tok_s`, split by `completion_tokens`
                  (the warm cohort all asked for the same generation length, the cold one differs);
  the steps they rode - `step timing` lines. A group reading a prompt bills a chunk of
                  `--long-pipeline-micro`/`--max-batch-tokens` (hundreds to 8192 tokens); a group that
                  is only decoding bills its draft length (tens). `max(chunk_tokens) >= 256` with
                  `decode_rows >= 1` is therefore a step where reading and decoding shared the wall
                  clock, which is what `pipe.rs:148` forces during a storm.

One line of JSON, so arms can be `sort`ed against each other. The number that decides a shape is
`warm_tg_p50` paired against the same arm without the flags; `mixed_step_ms_p50` says why.

usage: yieldreport.py <log> <warm.jsonl> <cold.jsonl> <delay_s>
"""
import calendar
import json
import re
import statistics
import sys

PROMPT_CHUNK = 256          # below this a group's chunk is a decode draft, not a prompt read
TS = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2}):(\d{2})\.(\d+)Z")
STEP = re.compile(r"step timing .*?step=(\d+) groups=(\d+) chunk_tokens=\[([^\]]*)\]"
                  r" decode_rows=(\d+) verify=(\S+) step_ms=([0-9.]+)"
                  r"(?:.*?roofline_pct=([0-9.]+) link_gb_s=([0-9.]+))?")
DONE = re.compile(r"request done prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
                  r" queue_ms=([0-9.]+) priority=\d+ seconds=([0-9.]+) prefill_seconds=([0-9.]+)"
                  r"(?: decode_tok_s=([0-9.]+))?")


def stamp(line):
    m = TS.match(line)
    if not m:
        return None
    y, mo, d, h, mi, s = [int(x) for x in m.groups()[:6]]
    return calendar.timegm((y, mo, d, h, mi, s, 0, 0, 0))


def pctl(xs, q):
    """Nearest-rank percentile: a boot has dozens of samples, not millions."""
    if not xs:
        return None
    a = sorted(xs)
    return a[min(len(a) - 1, int(q * (len(a) - 1) + 0.5))]


def med(xs):
    return round(statistics.median(xs), 2) if xs else None


def num(x):
    return round(x, 3) if x is not None else None


def main():
    log, warmf, coldf, delay = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])
    steps, dones = [], []
    t0 = None
    with open(log, "r", errors="replace") as fh:
        for line in fh:
            ts = stamp(line)
            if ts is None:
                continue
            if t0 is None:
                t0 = ts
            m = STEP.search(line)
            if m:
                chunks = [int(x) for x in m.group(3).replace(" ", "").split(",") if x]
                steps.append({"at": ts, "step": int(m.group(1)), "groups": int(m.group(2)),
                              "maxchunk": max(chunks) if chunks else 0,
                              "rows": int(m.group(4)), "ms": float(m.group(6)),
                              "roof": float(m.group(7)) if m.group(7) else None,
                              "link": float(m.group(8)) if m.group(8) else None})
                continue
            m = DONE.search(line)
            if m:
                dones.append({"at": ts, "ptok": int(m.group(1)), "ctok": int(m.group(3)),
                              "queue_ms": float(m.group(4)), "sec": float(m.group(5)),
                              "pf": float(m.group(6)),
                              "tg": float(m.group(7)) if m.group(7) else None})

    out = {"log": log.rsplit("/", 1)[-1], "steps": len(steps), "done": len(dones),
           "delay_s": delay}

    # Cohorts: the warm streams all asked for the same number of tokens, the cold insert asked for
    # another. Fall back to the harness' own jsonl when the log carries no usable `decode_tok_s`.
    counts = {}
    for d in dones:
        if d["ctok"] >= 2 and d["tg"]:
            counts[d["ctok"]] = counts.get(d["ctok"], 0) + 1
    warm = cold = None
    if counts:
        wctok = max(counts, key=lambda k: (counts[k], k))
        warm = [d for d in dones if d["ctok"] == wctok and d["tg"]]
        others = sorted([d for d in dones if d["ctok"] != wctok and d["tg"] and d["ctok"] >= 2],
                        key=lambda d: d["at"])
        cold = others[0] if others else None
    if not warm and warmf:
        w = last_json(warmf)
        if w and w.get("tg_all"):
            warm = [{"tg": t} for t in w["tg_all"]]
            out["warm_src"] = "jsonl"

    if warm:
        tgs = [d["tg"] for d in warm]
        out["warm_n"] = len(tgs)
        out["warm_tg_p50"] = med(tgs)
        out["warm_tg_p25"] = num(pctl(tgs, 0.25))
        out["warm_tg_min"] = num(min(tgs))
        out["warm_tg_max"] = num(max(tgs))

    # The storm window: from when the cold stream entered until it finished.
    begin, end = t0 + delay, t0
    if cold:
        begin, end = cold["at"] - int(cold["sec"]), cold["at"] + 1
        out["cold_ptok"] = cold["ptok"]
        out["cold_pf_s"] = num(cold["pf"])
        out["cold_wall_s"] = num(cold["sec"])
        out["cold_queue_s"] = num(cold["queue_ms"] / 1000.0)
        out["cold_tg"] = num(cold["tg"])
        out["cold_seen"] = True
        if coldf:
            c = last_json(coldf)
            if c:
                out["cold_wall_cli"] = c.get("wall")
    else:
        out["cold_seen"] = False
        if steps:
            end = max(s["at"] for s in steps) + 1

    inwin = [s for s in steps if begin <= s["at"] <= end and s["rows"] >= 1]
    mixed = [s for s in inwin if s["maxchunk"] >= PROMPT_CHUNK]
    calm = [s for s in inwin if s["maxchunk"] < PROMPT_CHUNK]
    out["steps_decode"] = len(inwin)
    out["mixed_steps"] = len(mixed)
    out["mixed_share"] = round(100.0 * len(mixed) / len(inwin), 1) if inwin else None
    out["mixed_step_ms_p50"] = med([s["ms"] for s in mixed])
    out["mixed_step_ms_p90"] = num(pctl([s["ms"] for s in mixed], 0.9))
    out["mixed_rows_p50"] = med([s["rows"] for s in mixed])
    out["calm_step_ms_p50"] = med([s["ms"] for s in calm])
    out["calm_rows_p50"] = med([s["rows"] for s in calm])
    # Whole-boot numbers too: a mis-detected cohort should not hide the shape of the run.
    allmix = [s for s in steps if s["rows"] >= 1 and s["maxchunk"] >= PROMPT_CHUNK]
    allcalm = [s for s in steps if s["rows"] >= 1 and s["maxchunk"] < PROMPT_CHUNK]
    out["boot_decode_steps"] = len(allmix) + len(allcalm)
    out["boot_mixed_share"] = (round(100.0 * len(allmix) / (len(allmix) + len(allcalm)), 1)
                               if (allmix or allcalm) else None)
    out["boot_calm_step_ms_p50"] = med([s["ms"] for s in allcalm])
    out["boot_mixed_step_ms_p50"] = med([s["ms"] for s in allmix])
    # Bytes were not the constraint on the steps that cost the ready streams: a mixed step moves
    # model traffic at a fraction of the C2C rating, it simply spends the wall clock reading a prompt.
    out["mixed_roof_pct_p50"] = med([s["roof"] for s in mixed if s["roof"] is not None])
    out["mixed_link_gb_s_p50"] = med([s["link"] for s in mixed if s["link"] is not None])
    out["calm_link_gb_s_p50"] = med([s["link"] for s in calm if s["link"] is not None])
    # What a ready stream earns per step of each kind: one sample per step, whoever rode it.
    if out["mixed_step_ms_p50"]:
        out["tg_if_mixed"] = round(1000.0 / out["mixed_step_ms_p50"], 2)
    if out["calm_step_ms_p50"]:
        out["tg_if_calm"] = round(1000.0 / out["calm_step_ms_p50"], 2)
    print(json.dumps(out, sort_keys=True))


def last_json(path):
    try:
        with open(path) as fh:
            lines = [x for x in fh.read().splitlines() if x.strip().startswith("{")]
        return json.loads(lines[-1]) if lines else None
    except Exception:
        return None


if __name__ == "__main__":
    main()
