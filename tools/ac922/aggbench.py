#!/usr/bin/env python3
"""Measure aggregate decode on the engine's own numbers, not the client's token count.

usage: aggbench.py <label> <C> <win_tokens> <gen_tokens> [port] [log]

Why not read the stream: the served model spends the whole output budget on its chain of
thought, so a client that counts `output_text.delta` sees zero tokens on a fixture prompt
(measured 2026-12-03: 1024 reasoning deltas, 0 content deltas at max_output_tokens=1024).
The engine logs one `request done` line per request carrying `decode_tok_s`, measured from
completion tokens over the request's own decode span, so the aggregate is the sum of those
over the C concurrent requests of the pass. That is the number the multi-agent lane gets.

Prompts are per-stream distinct and filled with fresh text at the box's measured 3.262
chars/token, so the block-chain dedup cannot turn a cold pass into a fake warm one.
"""
import calendar
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
import zlib

LABEL = sys.argv[1]
C = int(sys.argv[2])
WIN = int(sys.argv[3])
GEN = int(sys.argv[4])
PORT = sys.argv[5] if len(sys.argv) > 5 else "8090"
LOG = sys.argv[6] if len(sys.argv) > 6 else None

KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
URL = "http://127.0.0.1:%s/v1/chat/completions" % PORT
CHARS = 3.262
DONE = re.compile(
    r"request done.*?prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
    r".*?seconds=([\d.]+) prefill_seconds=([\d.]+)(?: decode_tok_s=([\d.]+))?")

WORDS = ("reservoir sluice bearing gate strainer spillway penstock trunnion hinge actuator "
         "sediment weir apron cofferdam bulkhead handrail anemometer standpipe")

# Filler matters: a repeated sentence is trivially predictable, so MTP acceptance on synthetic
# filler measured 0.969 (panel, 1251 drafts) against the ~0.74 that real agent traffic gets, and
# every tg number from such a pass is inflated. Pass a prose file (the repo's own docs work) and
# the fixture rotates whole paragraphs through a seeded permutation, so the text stays varied.
# ASCII prose, or the token calibration breaks: the anatomy doc is Chinese-heavy and measured
# 1.9 tokens per 3.262 chars, which silently turned an "8K" arm into a 15.5K one. `serving.md`
# is 100% ASCII, and CHARS stays overridable for any other source.
PROSE_FILE = os.environ.get(
    "AGG_PROSE", "/data/work/legion-src-tier/docs/serving.md")
CHARS = float(os.environ.get("AGG_CHARS", CHARS))
_PROSE = None


PROSE_LOCK = threading.Lock()


def prose_units():
    """Paragraphs of real prose, long enough that no two windows see the same stretch.

    Built once, under a lock, and published only when complete. The unguarded version let two
    threads both see `_PROSE is None` and each publish a fresh list while the other was appending,
    which handed a caller a list whose length disagreed with the index table built from it: the
    full-window arm (4x260076) died in every thread with `ZeroDivisionError` on `t % len(rng)`
    (measured 2026-12-03 11:47, `requests_ok: 0`), and an arm that cannot build its prompt is not a
    measurement at all.
    """
    global _PROSE
    with PROSE_LOCK:
        if _PROSE is not None:
            return _PROSE
        built = []
    if PROSE_FILE and os.path.exists(PROSE_FILE):
        buf = []
        for line in open(PROSE_FILE, errors="ignore"):
            line = line.strip()
            if len(line) < 40:
                if sum(len(x) for x in buf) > 300:
                    built.append(" ".join(buf))
                buf = []
            else:
                buf.append(line)
            if sum(len(x) for x in buf) > 1200:
                built.append(" ".join(buf))
                buf = []
        if buf:
            built.append(" ".join(buf))
    if not built:
        built = [" ".join(WORDS)]
    with PROSE_LOCK:
        _PROSE = built
    return built


ARM = re.sub(r"-k\d+$", "", LABEL)


def prompt(i):
    """A fresh, non-repeating body of `WIN` tokens. The salt keys the *pair* (`ARM`, `i`), so
    neither two streams of one pass nor two passes of one arm share a prefix.

    `ARM` is the label minus a trailing `-k<N>` (line ~98), which is the whole lever the regime
    rests on: label passes `arm-c4-k1`, `arm-c4-k2` and they share a text, so pass 1 fills the
    block chain and pass 2 measures it warm; label them `arm-c4-1`, `arm-c4-2` (no `k`) and every
    pass is its own cold arm. `cshape.sh` does the second by default and the first under `WARM=1`.
    Get this wrong and a "cold" ladder quietly measures a hydrated tier: the disk tier is shared
    across restarts, so re-using a label across boots is a warm measurement of text an earlier boot
    already paid for, whatever this boot did.

    Measured otherwise on 2026-12-12 (#60.10): with `sum(ord(ARM) + ord(str(i)))` the label's tail
    digit and the stream index cancel - `sum(ord("...-c12-1")) + ord("1")` equals
    `sum(ord("...-c12-2")) + ord("0")` - so one arm's stream 1 *was* the next arm's stream 0, down
    to the unit order. A C=12 pass therefore re-ran text a neighbouring pass had already sent, the
    block chain dedup caught it (`warm` 10/12 on a label never used before), and the aggregate read
    high. A CRC over the pair has no such additive inverse, and unlike `hash()` it is the same in
    every process, which the fill/measure pairing depends on."""
    salt = zlib.crc32(("%s\0%d" % (ARM, i)).encode())
    units = prose_units()
    rng = [j for j in range(len(units))]
    if len(rng) < 2:                                       # one unit: nothing to permute
        rng = [0, 0]
    for j in range(len(rng) - 1, 0, -1):                   # deterministic Fisher-Yates on the salt
        k = (salt * (j + 13) + 7919 * j) % (j + 1)
        rng[j], rng[k] = rng[k], rng[j]
    para = []
    n = 0
    t = 0
    while n < WIN:
        unit = units[rng[t % len(rng)]]
        line = "stream %d step %d: %s " % (i, t, unit)
        n += len(line) / CHARS
        para.append(line)
        t += 1
    body = "".join(para)[: int(WIN * CHARS)]
    return "case %s stream %d\n%s\nList the numbered items in this passage, one line each." % (
        ARM, i, body)


def fire(i, out, text):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": GEN, "temperature": 0}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                 headers={"content-type": "application/json",
                                          "authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=5400) as r:
            json.loads(r.read().decode("utf-8", "replace"))
        out[i] = {"ok": True, "wall": round(time.time() - t0, 1)}
    except Exception as e:                                  # noqa: BLE001
        out[i] = {"ok": False, "err": "%s: %s" % (type(e).__name__, e),
                  "wall": round(time.time() - t0, 1)}


WINRE = re.compile(r"(?:decode step timing step=(\d+)|piped round timing round=(\d+))")
WMS = re.compile(r"(?:step_ms|round_ms)=([\d.]+)")
WSEQ = re.compile(r"seqs=(\d+)")
WROW = re.compile(r"rows=(\d+)")
WSUB = re.compile(r"submit_ms=([\d.]+)")
WINF = re.compile(r"in_flight=(\d+)")
WGRP = re.compile(r"group=(\d+)")


def round_bill(t0, t1):
    """The pipelined rounds of one pass, as the engine billed them (docs #60.9).

    `windows_since` gives a round's wall by shape; this gives the three numbers that decide
    whether the lane is overlapping or merely round-robinning:
    - `groups`: which group ids a round was logged for. One id with `LEGION_DEBUG_STEP_TIMING<=2`
      is a sampling phase, not a stall - the counter only advances on rounds that let a group out
      and the groups alternate, so an even stride sees one of them (#60.9(1); break it with 3).
    - `in_flight`: pieces left at the round's barrier, read *after* `pipe_round_end`, so G groups
      show G-1 here and a 1 is expected at G=2 - it is not the depth.
    - `submit_share`: host launch as a fraction of the round. `pooled = passes.len() > 1` in
      `src/model/core/exec/pipe.rs` means a single piece in flight runs its launch on the engine
      thread, so this share is what a deeper window has to buy back.
    Empty without a log path; medians only, since a pass's tail is a different shape than its head.
    """
    if not LOG:
        return {}
    try:
        raw = subprocess.run(["tail", "-c", str(8 << 20), LOG], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE).stdout.decode("utf-8", "replace").splitlines()
    except OSError:
        return {}
    sub, rnd, grp, inf = [], [], set(), {}
    for line in raw:
        if "piped round timing" not in line:
            continue
        m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", line)
        if m is None:
            continue
        t = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))
        if not (t0 - 1 <= t <= t1 + 1):
            continue
        a, b = WSUB.search(line), WMS.search(line)
        if a and b:
            sub.append(float(a.group(1)))
            rnd.append(float(b.group(1)))
        g = WGRP.search(line)
        if g:
            grp.add(int(g.group(1)))
        f = WINF.search(line)
        if f:
            k = int(f.group(1))
            inf[k] = inf.get(k, 0) + 1
    if not sub:
        return {}

    def med(v):
        return sorted(v)[len(v) // 2]

    return {"n": len(sub), "groups": sorted(grp), "in_flight": inf,
            "submit_ms": round(med(sub), 2), "round_ms": round(med(rnd), 2),
            "submit_share": round(med(sub) / med(rnd), 3) if med(rnd) else None}


def windows_since(t0, t1):
    """Window lines logged between t0 and t1, bucketed by (path, seqs, rows) -> [ms]."""
    if not LOG:
        return {}
    try:
        raw = subprocess.run(["tail", "-c", str(8 << 20), LOG], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE).stdout.decode("utf-8", "replace").splitlines()
    except OSError:
        return {}
    out = {}
    for line in raw:
        m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", line)
        if m is None or WINRE.search(line) is None:
            continue
        t = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))
        if not (t0 - 1 <= t <= t1 + 1):
            continue
        mm = WMS.search(line)
        if mm is None:
            continue
        seq = WSEQ.search(line)
        row = WROW.search(line)
        key = ("piped" if "piped round" in line else "whole",
               int(seq.group(1)) if seq else 1, int(row.group(1)) if row else 0)
        out.setdefault(key, []).append(float(mm.group(1)))
    return {k: sorted(v) for k, v in out.items()}


def log_since(t0):
    """`request done` lines logged at or after epoch seconds `t0`."""
    if not LOG:
        return []
    try:
        raw = subprocess.run(["tail", "-c", str(8 << 20), LOG], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE).stdout.decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    out = []
    for line in raw:
        m = re.match(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})", line)
        if m is None or "request done" not in line:
            continue
        # Log stamps are UTC (they end in Z); time.mktime would read them as local.
        t = calendar.timegm(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))
        if t >= t0:
            out.append(line)
    return out


def main():
    t0 = time.time()
    out = {}
    # Built in the main thread, in order: the window must open with all C prompts already resident,
    # and a prompt built by a worker can race the shared prose table (see prose_units).
    texts = [prompt(i) for i in range(C)]
    threads = [threading.Thread(target=fire, args=(i, out, texts[i])) for i in range(C)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    t1 = time.time()
    wall = t1 - t0
    wins = windows_since(t0, t1)

    rows = []
    for line in log_since(t0):
        m = DONE.search(line)
        if m:
            v = [float(x) if x else 0.0 for x in m.groups()]
            rows.append((int(v[0]), int(v[1]), int(v[2]), v[3], v[4], v[5]))
    # Own-request identification: on a shared port foreign traffic lands in the same time slice,
    # so match on the shape the arm asked for (prompt within the tokenizer's spread of WIN, and a
    # full `GEN`-token completion) rather than on "anything after t0".
    # The model stops early on these fixture asks (measured 484-1602 completions at max_tokens
    # 2048), so the completion floor stays loose; the prompt band is what separates this arm from
    # co-resident traffic.
    done = [r for r in rows if abs(r[0] - WIN) <= 0.15 * WIN and r[2] >= GEN * 0.2]
    agg = sum(r[5] for r in done)
    cold = sum(1 for r in done if r[1] == 0)
    prompt_new = sum(r[0] - r[1] for r in done)
    pf = sum(r[4] for r in done)
    # `agg_tok_s` above is a SUM of per-request rates, which is only a machine throughput when the
    # decode phases actually overlap. In the deep cold band they do not: each stream's ~28 s decode
    # finishes long before the next stream's ~250 s prefill does, so a C=4 arm can report agg 91.3
    # while the engine ran one sequence at a time (AC922 #60.10g: `admission ledger` showed 62/62
    # seconds blocked on `stop_prefill_slots`, and no two decode windows intersected). These two
    # fields say what the sum cannot: how many decode seconds there were inside the arm's wall, and
    # what the machine really emitted per second. Shallow arms keep overlap_frac near C, which is
    # the evidence that their agg is honest.
    dec_s = sum(max(r[3] - r[4], 0.0) for r in done)
    out_tok = sum(r[2] for r in done)
    print(json.dumps({
        "label": LABEL, "C": C, "win": WIN, "gen": GEN, "wall_s": round(wall, 1),
        "requests_ok": sum(1 for v in out.values() if v["ok"]),
        "logged": len(done), "cold": cold,
        "agg_tok_s": round(agg, 1) if agg else None,
        "decode_s": round(dec_s, 1),
        "overlap_frac": round(dec_s / wall, 3) if wall else None,
        "out_tok_s": round(out_tok / wall, 2) if wall else None,
        "per_stream_p50": (round(sorted(r[5] for r in done)[len(done) // 2], 1) if done else None),
        "per_stream_min": (round(min(r[5] for r in done), 1) if done else None),
        "pp_tok_s": round(prompt_new / pf, 0) if pf else None,
        "warm": len(done) - cold,
        "windows": {("%s/%d/%d" % k): {"n": len(v), "p50": round(v[len(v) // 2], 2)}
                    for k, v in sorted(wins.items())},
        "rounds": round_bill(t0, t1),
        "errs": [v.get("err") for v in out.values() if not v["ok"]][:2],
        "matched": [[r[0], r[1], round(r[5], 1)] for r in done][:8],
        "other": len(rows) - len(done),
    }))


if __name__ == "__main__":
    main()
