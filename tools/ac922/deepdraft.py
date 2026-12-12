#!/usr/bin/env python3.11
"""deepdraft.py - the boot assertion that would have caught #60.10b (#60.10m: now calibrated, on
real prose, on the warm form, and with a token-count assertion so a mis-calibrated fixture cannot
report a shallow-band number under a deep-band label).

A draft gate set wrong is invisible to every quality gate we run: MTP verification is exact, so a
lane that stops drafting inside the deep band still passes det x3, the six fixtures, NIAH and
divprobe. Only throughput changes, and by the time a throughput number is collected the config is
already in production. So the drafting claim needs a performance assertion in the boot's acceptance
list, beside the quality ones.

One deep stream, run `--passes` times: pass 1 is cold (it pays the ~250 s prefill), later passes are
answered by the block chain. We assert on the **last** pass, because that is the regime a follow-up
turn of an agent session lives in, and #60.10l measures cold -> warm at ~15% on this shape. Both
halves of the claim are read back:

  1. the window drafts: `decode step timing` for the span carries `rows=1 verify=true`
     (`rows = decoding.len()` at `src/engine/lm.rs:10687`, `verify = plan.verify`, which is
     `n_tok > 1` at `src/engine/lm.rs:10796`);
  2. the drafts pay: tokens per step = tg * step_ms / 1000 is above `--min-tps` - on the shipped
     6-card shape that is 2.01 drafting against 0.97 not drafting (#60.10l), so 1.4 splits them.

A lane failing (1) has a depth or a batch gate firing; one that passes (1) and fails (2) is drafting
at a depth where the verify rows cost more than they save - the trade `src/spec/adaptive.rs:43`
warns about, which is worth a number rather than a guess.

usage: deepdraft.py [--log PATH] [--window N] [--gen N] [--passes N] [--seed N]
                    [--min-tg F] [--min-tps F]     (default --window 163840, the non-repeating
                    ASCII-prose budget: 610 K chars of English repo docs = ~187 K tokens)
env:   LB_URL (default http://127.0.0.1:8090), LB_API_KEY, LB_MODEL, DD_PROSE, DD_CHARS
exit:  0 pass, 1 fail (the verdict line says which)
"""

import json
import os
import re
import statistics
import sys
import time
import urllib.request

LOGS = "/data/work/legion/logs"
# Same rationale as aggbench.py: synthetic filler is trivially predictable, and MTP acceptance on it
# (0.969 measured on the panel) inflates every tg. Real ASCII prose from the repo's own docs keeps
# the fixture honest. ASCII or the calibration breaks on CJK.
# ASCII only: the ratio probe measures whatever it is given, and a CJK corpus (the concatenated
# docs/ tree, 2.115 chars/token) buys a fixture 6% short of the band named. The repo's English docs
# give ~610 K ASCII chars = ~187 K tokens, so the default window is inside the non-repeating budget;
# repeats are not neutral here - a numbered list the model can count forward through drafts at 5.87
# tokens/step (#60.10m), which is the same inflation as synthetic filler.
DEFAULT_PROSE = os.environ.get("DD_PROSE", "/data/work/legion-src-tier/docs/serving.md")
FALLBACK_WORDS = ("reservoir sluice bearing gate strainer spillway penstock trunnion hinge actuator "
                  "sediment weir apron cofferdam bulkhead handrail anemometer standpipe").split()
CAL_PROBE = 4096            # tokens for the chars/token probe (~4 s of prefill)
CAL_FALLBACK = float(os.environ.get("DD_CHARS", "3.262"))
CAL_TOL = 0.02              # the fixture must land within 2% of --window tokens


def prose_units():
    path = DEFAULT_PROSE
    if not os.path.exists(path):
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, "..", "..", "docs", "serving.md")
    if not os.path.exists(path):
        return [" ".join(FALLBACK_WORDS)]
    out, buf, n = [], [], 0
    for line in open(path, errors="ignore"):
        line = line.strip()
        if len(line) < 40:
            if n > 300:
                out.append(" ".join(buf))
            buf, n = [], 0
        else:
            buf.append(line)
            n += len(line)
        if n > 1200:
            out.append(" ".join(buf))
            buf, n = [], 0
    if buf and n > 300:
        out.append(" ".join(buf))
    return out or [" ".join(FALLBACK_WORDS)]


def opts(argv):
    o = {"window": 163840, "gen": 1024, "min_tg": 30.0, "min_tps": 1.4, "log": "",
         "passes": 2, "seed": 0}
    i = 0
    while i < len(argv):
        key = argv[i].lstrip("-").replace("-", "_")
        if key not in o:
            raise SystemExit("unknown option --" + key.replace("_", "-"))
        o[key] = argv[i + 1] if key == "log" else type(o[key])(argv[i + 1])
        i += 2
    return o


def salted(units, salt, chars):
    """`chars` of non-repeating prose: a deterministic Fisher-Yates over the units keyed by `salt`
    (the same construction aggbench uses, so a label/seed pair names one text everywhere)."""
    order = list(range(len(units))) if len(units) > 1 else [0, 0]
    for j in range(len(order) - 1, 0, -1):
        k = (salt * (j + 13) + 7919 * j) % (j + 1)
        order[j], order[k] = order[k], order[j]
    out, n, t = [], 0, 0
    while n < chars:
        line = "step %d: %s " % (t, units[order[t % len(order)]])
        out.append(line)
        n += len(line)
        t += 1
    return "".join(out)[:chars]


def post(base, key, model, content, gen, timeout):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": content}],
                       "max_tokens": gen, "temperature": 0}).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + key})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode()), time.time() - t0


def calibrate(base, key, model, units):
    """chars/token as the engine counts it: build a known probe, ask, divide by `usage.prompt_tokens`.
    Returns (ratio, probe_tokens). A stale hand-set constant is what made a 260076 arm a 166625 one."""
    text = salted(units, 20261213, CAL_PROBE * 8)          # generous: truncated below
    for _ in range(2):
        probe = text[: int(CAL_PROBE * CAL_FALLBACK)]
        try:
            got, _ = post(base, key, model, probe, 1, 600)
        except Exception as exc:                            # noqa: BLE001
            print("DEEPDRAFT-WARN calibration probe failed (%s), using %.3f" % (exc, CAL_FALLBACK))
            return CAL_FALLBACK, 0
        ptok = int(got.get("usage", {}).get("prompt_tokens", 0)) or 0
        if ptok < CAL_PROBE * 0.5:
            print("DEEPDRAFT-WARN probe answered prompt_tokens=%d, using %.3f" % (ptok, CAL_FALLBACK))
            return CAL_FALLBACK, 0
        ratio = len(probe) / ptok
        if 0.5 <= ratio <= 20.0:
            return ratio, ptok
    return CAL_FALLBACK, 0


def steps(text):
    rows = re.findall(r"rows=(\d+) verify=(true|false) step_ms=([\d.]+)", text)
    deep = [(v, float(ms)) for r, v, ms in rows if r == "1"]
    return deep


def newest_log():
    names = [f for f in os.listdir(LOGS) if f.startswith("legion-")]
    return os.path.join(LOGS, max(names, key=lambda f: os.path.getmtime(os.path.join(LOGS, f))))


DONE_RE = re.compile(r"prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+)"
                     r".*?\bseconds=([\d.]+) prefill_seconds=([\d.]+)"
                     r"(?: decode_tok_s=([\d.]+))?")


def report(tag, text, window, gen):
    """One pass -> its shape: tg, tokens/step, verify counts, prompt/cached/completion.

    The field order in `request done` is `seconds` (the whole request) then `prefill_seconds` then
    `decode_tok_s`; a capture that stops after the second group silently reports the prefill time as
    the rate, which is what made a healthy 49.7 tok/s warm pass read as 0.22 (#60.10m). tg is
    recomputed from `completion/(seconds - prefill_seconds)` when the engine omits it.
    """
    done = [l for l in text.splitlines() if "request done" in l]
    if not done:
        return None
    m = DONE_RE.search(done[-1])
    if not m:
        return None
    ptok, cached, comp = int(m.group(1)), int(m.group(2)), int(m.group(3))
    wall_s, pf = float(m.group(4)), float(m.group(5))
    tg = float(m.group(6)) if m.group(6) else (comp / (wall_s - pf) if wall_s > pf else 0.0)
    deep = steps(text)
    n_true = sum(1 for v, _ in deep if v == "true")
    span = [x for v, x in deep if v == "true"] or [x for _, x in deep]
    p50 = statistics.median(span) if span else 0.0
    tps = tg * p50 / 1000.0 if p50 else 0.0
    warm = ptok and cached > 0.9 * ptok
    full = comp >= 0.9 * gen
    print("  [%s] prompt=%d cached=%d completion=%d seconds=%.1f prefill_s=%.1f decode_tok_s=%.2f "
          "| rows=1 steps verify=true %d / false %d, step_ms p50 %.2f, tokens/step %.2f%s"
          % (tag, ptok, cached, comp, wall_s, pf, tg, n_true, len(deep) - n_true, p50, tps,
             "" if (warm and full) else (" [not-warm]" if not warm else "") +
             ("" if full else " [short-answer: the model stopped at %d tokens, its rate is not the "
                                    "band's]" % comp)))
    if ptok and abs(ptok - window) > CAL_TOL * window:
        print("  [%s] NOTE prompt_tokens=%d is %.1f%% off the %d requested - the fixture is not the "
              "band named" % (tag, ptok, 100.0 * (ptok - window) / window, window))
    return {"tg": tg, "tps": tps, "true": n_true, "false": len(deep) - n_true, "ptok": ptok,
            "cached": cached, "comp": comp, "warm": warm, "full": full, "steps": len(deep)}


def main():
    o = opts(sys.argv[1:])
    base = os.environ.get("LB_URL", "http://127.0.0.1:8090")
    key = os.environ.get("LB_API_KEY", "")
    model = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
    log = o["log"] or newest_log()
    units = prose_units()
    ratio, cal = calibrate(base, key, model, units)
    # A new seed names a text no boot has paid for. Reusing a seed across boots is a warm measurement
    # of cold work - the conv-tier survives restarts (aggbench's ARM rule, #60.10e).
    seed = o["seed"] or int(time.time())
    body = salted(units, seed, int(o["window"] * ratio))
    text = ("case deepdraft seed %d\n%s\nList the numbered items in this passage, one line each."
            % (seed, body))
    print("deepdraft log=%s window=%d gen=%d passes=%d chars/token=%.3f (probe %d tok) seed=%d"
          % (os.path.basename(log), o["window"], o["gen"], o["passes"], ratio, cal, seed))

    last = None
    passes = []
    for p in range(o["passes"]):
        size0 = os.path.getsize(log)
        t0 = time.time()
        try:
            post(base, key, model, text, o["gen"], 3600)
        except Exception as exc:                            # noqa: BLE001
            print("DEEPDRAFT-FAIL request %d: %s" % (p + 1, exc))
            return 1
        wall = time.time() - t0
        time.sleep(2)
        with open(log, "r", errors="replace") as f:
            f.seek(size0)
            chunk = f.read()
        tag = "pass%d %s wall=%.0fs" % (p + 1, "cold" if p == 0 else "warm", wall)
        got = report(tag, chunk, o["window"], o["gen"])
        if got is None:
            print("DEEPDRAFT-FAIL no parsable `request done` appended to %s"
                  % os.path.basename(log))
            return 1
        last = got
        passes.append(got)

    # Assert on the last pass that is both the regime under test (answered by the block chain) and
    # long enough to average over: a pass that stops after a few tokens has a rate of its own, not
    # the band's, and a pass served cold measures prefill.
    claim = next((p for p in reversed(passes) if p["warm"] and p["full"]), None)
    if claim is None:
        print("DEEPDRAFT-NOFORM no pass was both chain-answered and complete (%d passes: %s) - "
              "the assertion needs %d tokens of ASCII prose, which is why --passes >= 2"
              % (len(passes), ", ".join("warm=%d full=%d" % (p["warm"], p["full"]) for p in passes),
                 int(0.9 * o["gen"])))
        return 1
    last = claim
    fails = []
    if abs(last["ptok"] - o["window"]) > CAL_TOL * o["window"]:
        fails.append("the fixture is %d tokens, not the %d under test (calibration %.3f)"
                     % (last["ptok"], o["window"], ratio))
    if last["tg"] < o["min_tg"]:
        fails.append("tg %.2f < %.2f" % (last["tg"], o["min_tg"]))
    if not last["steps"]:
        fails.append("no single-row decode steps sampled (is LEGION_DECODE_TIMING on? is --gen "
                     "large enough to fill a window?)")
    elif last["true"] * 2 < last["false"]:
        fails.append("the deep window is not drafting (verify=true %d vs false %d): a depth or "
                     "batch gate is firing" % (last["true"], last["false"]))
    elif last["tps"] < o["min_tps"]:
        fails.append("drafts do not pay at this depth: %.2f tokens/step < %.2f"
                     % (last["tps"], o["min_tps"]))
    elif last["tps"] > 3.0:
        fails.append("tokens/step %.2f is above what a verify window of this shape can yield - the "
                     "fixture is predictable text, so it measures its own repetition and not the "
                     "band" % last["tps"])
    if fails:
        print("DEEPDRAFT-FAIL " + "; ".join(fails))
        return 1
    print("DEEPDRAFT-OK tg=%.2f tokens/step=%.2f drafting=%d/%d at %d tokens (warm form)"
          % (last["tg"], last["tps"], last["true"], last["steps"], last["ptok"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
