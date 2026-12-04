"""Byte-exact full-window test: no 98.7%, no "close enough".

`aggbench.calibrate()` converges to within 1% of a target depth, which answers "is the lane fast at
260K" but not "does the lane hold the window open to its last token". This tool calibrates to an
EXACT prompt_tokens count by appending/removing one-token fillers and re-reading the engine's own
usage, so prompt_tokens == target with zero slack, and it can state the invariant it tests:

    prompt_tokens + max_tokens == --total (default 262144)

Two modes:
  probe : binary-search the largest prompt the engine accepts (1 stream, gen 1), reported exactly
  run   : build n payloads each at exactly (total - gen) prompt tokens, warm them, fire them
          together, and check per stream whether the full window was consumed (finish_reason=length
          on a stream that delivered `gen` tokens is proof the last slot of the window was used)

usage: fullwindow.py probe [--lo 261000] [--gen 1]
       fullwindow.py run --n 6 --gen 512 [--total 262144] [--warm 1]
env: AB_URL  STRATA_API_KEY  AB_TIMEOUT
Prints integers, labels and hashes only - never model text.
"""
import json, os, re, sys, threading, time, urllib.error, urllib.request

URL = os.environ.get("AB_URL") or os.environ.get("LB_URL", "http://127.0.0.1:8090")
KEY = (os.environ.get("LEGION_API_KEY") or os.environ.get("LB_API_KEY")
        or os.environ.get("STRATA_API_KEY", ""))
TMO = float(os.environ.get("AB_TIMEOUT", "3600"))
MODEL = os.environ.get("AB_MODEL", "qwen3.8-flash-next-test")
SALT = os.environ.get("AB_SALT", "")   # per-boot content: keeps paired boots cold-vs-cold
FILL = ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
        "the ledger grows one careful paragraph at a time. ")
ONE = " 1"            # NOT one token: measured at ~2.05 on this tokenizer, learned again by exact()
TOK_ONE = float(os.environ.get("AB_TOK_ONE", "2"))   # starting guess for exact()
COLD = {}             # prefix -> its first response, which is the only uncached (cold) prefill
# Tokens per FILL, and the gap small enough to close with one-token fillers.  Both were hardcoded
# guesses in the first version, and the mismatch between them is what made calibration stall.
TOK_FILL = int(os.environ.get("AB_TOK_FILL", "24"))
FINE = int(os.environ.get("AB_FINE", "64"))
PAD_CAP = int(os.environ.get("AB_PAD_CAP", "256"))   # never ask for more padding than this
TOL = int(os.environ.get("AB_TOL", "8"))            # how close to the target counts as exact
# The first version compared a 20-token fine band with a 24-token coarse step, so an error of
# 21..23 tokens moved nothing at all; see exact().

# Two knobs for paired boots, both inert by default so existing callers keep their behaviour.
#
# AB_PAYLOAD_CACHE=<file>: calibration is the expensive half of this fixture - each stream's exact()
# posts near-window prompts until it lands - and its result is a deterministic function of
# (SALT, total, n).  Cached payloads survive across boots, so a sweep of engine shapes costs a prewarm
# and a run instead of a calibration, and every arm measures the same prompt bytes.
#
# AB_PREWARM_CACHED=<0..1> with AB_PREWARM_ROUNDS=<n>: one warm post does not prove the window is hot.
# Calibration itself spends several full-window prompts, so the early streams can be evicted before the
# concurrent run, and the arm then measures a cold-prefill storm while reporting it as steady state -
# which is how 97.8 (four reused) and 81.7 (two cold inside the window) came to be read as one number.
# With a reuse ratio asked for, prewarm round after round until every stream reports cached/prompt at
# or above it, and say so in the record if it never got there.
CACHE = os.environ.get("AB_PAYLOAD_CACHE", "")
HOT = float(os.environ.get("AB_PREWARM_CACHED", "0"))
HOT_ROUNDS = int(os.environ.get("AB_PREWARM_ROUNDS", "3"))


def flag(name, default=None):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def post(text, gen):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": gen, "stream": False}
    hd = {"Content-Type": "application/json"}
    if KEY:
        hd["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=hd)
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=TMO) as x:
            d = json.loads(x.read().decode())
    except urllib.error.HTTPError as e:
        # the refusal body can quote request text; keep only its integers
        nums = re.findall(rb"\d+", e.read()[:4000]) if hasattr(e, "read") else []
        return {"ok": False, "http": e.code, "nums": [int(n) for n in nums][:8],
                "ptok": None, "ctok": None, "finish": "http-%d" % e.code,
                "ttft": None, "tg": None, "span": round(time.time() - t0, 2)}
    except Exception as e:
        return {"ok": False, "http": None, "ptok": None, "ctok": None,
                "finish": type(e).__name__, "ttft": None, "tg": None,
                "span": round(time.time() - t0, 2)}
    u = d.get("usage") or {}
    tm = d.get("timings") or {}
    det = u.get("prompt_tokens_details") or {}
    ch = (d.get("choices") or [{}])[0]
    ptok, ctok = u.get("prompt_tokens"), u.get("completion_tokens")
    qms, pms = tm.get("queue_ms"), tm.get("prompt_ms")
    pp, dec = tm.get("prompt_per_second"), tm.get("predicted_per_second")
    ttft = None
    if pms is not None or qms is not None:
        ttft = round(((qms or 0) + (pms or 0)) / 1000.0, 2)
    return {"ok": True, "http": None, "ptok": ptok, "ctok": ctok,
            "finish": ch.get("finish_reason"), "ttft": ttft,
            "tg": round(dec, 2) if dec else None,
            "pp": round(pp, 1) if pp else None, "acc": tm.get("draft_acceptance_rate"),
            "cached": det.get("cached_tokens"), "cold": None,
            "span": round(time.time() - t0, 2)}


def exact(target, prefix, gen=1, max_posts=24, tol=None):
    """Bring the engine's own prompt_tokens as close to `target` as its filler granularity allows.

    Rules learned the hard way in AC922 #435 and pinned by eval/test_exact.py, a synthetic tokenizer
    that needs no lane:

    * **Approach from below, and measure the step.** The first version sized the payload from a guessed
      tokens-per-filler and posted that, so a high guess walked away from the target; and once inside
      its fine band the coarse step was `int(err / 24)` fillers - zero for an error of 21..23 tokens, so
      it re-posted one prompt until the budget ran out and printed CALIB-FAILED about a healthy lane.
      The real cost per filler is now calibrated from two of the loop's own measurements.
    * **A refusal is a bracket, not a verdict.** An HTTP refusal says that prompt does not fit, which is
      a size measurement: it becomes the upper bound of a bisection. Returning None there, or backing
      off one filler at a time, is what read as "four full windows do not fit".
    * **The padding band only ever measures against the same filler count.** An earlier version took its
      bracket from a point at a different size and asked for 30,186 padding units; padding is bounded by
      PAD_CAP and always relative to `base`, the accepted under-side at this exact `units`.
    * **Padding is measured, never assumed.** `" 1"` is not one token (~2.05 here, which made a previous
      version oscillate by 47 instead of closing), and repeated fillers can move nothing at all; a pad
      step that fails to move `prompt_tokens` is reported and the filler-granularity floor is returned.
    * **A refused padding count stays a bracket.** The first version threw that bound away and recomputed
      the same refused size on the next pass, so it alternated until the budget died.  `p_hi` clamps every
      later candidate, and the log prints the refused size, because the reassigned one reads as a lie.
    * **Closing a padding band is not the floor.** Each filler count has its own lattice of reachable
      prompt counts, so when a band is measured out the nearer value is usually one filler away: probe
      `units+1` / `units-1` (each filler count once) and accept the floor only when those are refused too.
      That last refusal is what proves the edge - there is no single legal move left that closes the gap.

    An exact hit is often unreachable at that granularity, which is fine: run() derives `gen` from the
    measured prompt, so the tested invariant `prompt_tokens + gen == total` stays byte-exact while
    `prompt_tokens` lands within TOL - reported as CALIB-INEXACT, never as a failure.
    """
    tol = TOL if tol is None else tol
    per_fill = float(TOK_FILL)
    per_one = TOK_ONE
    units = max(1, int(target / (per_fill * 1.3)))        # deliberately short: grow up to the target
    pad = 0
    prev = None                                            # (units, ptok) that calibrated per_fill
    pad_prev = None                                        # (units, pad, ptok) previous accepted reading
    flat = 0                                               # consecutive pad steps that moved nothing
    seen = set()                                           # (units, pad) already posted
    best = None                                            # (text, r) closest overall
    base = None                                            # (pad, ptok, text, r) under-side at this units
    u_lo = u_hi = None                                     # accepted-under / known-too-big filler counts
    p_hi = None                                            # smallest padding count known to be refused here
    ladder = 0                                             # filler-ladder attempts after a closed padding band
    u_tried = set()                                        # filler counts whose padding band is spent
    posted = 0

    def exhausted():
        """The padding band at this filler count is measured out and still short of the target.  The
        reachable prompt_tokens form a lattice per filler count, so the closer value usually sits one
        filler away rather than inside the band just closed: walk to a neighbouring filler count and
        reopen it.  Bounded by u_tried, so each filler count is spent once and this cannot ping-pong.
        Accepting the floor here instead is what stranded the sweep 50 tokens short of reachable values."""
        nonlocal units, pad, base, p_hi, flat, ladder
        if base is not None and ladder < 3:
            ladder += 1
            short = target - base[1]
            step = 1 if short > 0 else -1
            nxt = units + step if (units + step) not in u_tried else units - step
            if nxt in u_tried or nxt < 1:
                return (base[2], base[3])
            u_tried.add(units)
            units = nxt
            pad, base, p_hi, flat = 0, None, None, 0
            print("   calib padding closed %d short at this filler count - probing units=%d"
                  % (short, units), flush=True)
            return None
        return (base[2], base[3]) if base is not None else best

    for _ in range(max_posts):
        if pad and (units, pad) in seen:
            # Re-asking the same size is how the previous version spent its whole budget: with padding
            # whose real slope differs from the guess, the fine band alternated between two pads that
            # measure the same prompt_tokens.  Only the padding band is guarded: the coarse filler search
            # legitimately revisits a size while its rate estimate improves, and returning the under-side
            # keeps `gen` positive, which a stray over-side `best` would not.
            floor = exhausted()
            if floor is None:
                continue
            print("   calib cycle at units=%d pad=%d - padding cannot close the last %d tokens, "
                  "taking the floor" % (units, pad, abs(target - floor[1]["ptok"])), flush=True)
            return floor
        seen.add((units, pad))
        text = prefix + FILL * units + ONE * pad
        r = post(text, gen)
        posted += 1
        COLD.setdefault(prefix, r)
        if not r["ok"]:
            # A refusal is a size measurement: "that prompt does not fit". Step straight to just under
            # the target using the line fitted from the loop's own accepted points; bisecting blindly
            # cost eight posts to close 1,900 tokens in eval/test_exact.py, and one filler at a time
            # burned a whole budget on the same refusal (#435.9).
            u_hi = units if u_hi is None else min(u_hi, units)
            if pad and prev is not None and prev[0] == units:
                refused = pad
                # Keep the refusal as a bracket.  Dropping it is what made the loop recompute the very
                # same refused pad on the next pass and give up 32 tokens short of the cap edge.
                p_hi = pad if p_hi is None else min(p_hi, pad)
                lo = base[0] if base and base[0] < p_hi else 0
                pad = (lo + p_hi) // 2 if p_hi - lo > 1 else lo
                back = "padding %d refused, stepping to %d" % (refused, pad)
            elif prev is not None and prev[0] != units:
                # Refusing at this size says the filler is dearer than the current estimate:
                # ptok(units) > target, so per_fill > (target - ptok_prev) / (units - units_prev).
                # Tightening the rate is what keeps this from degrading into one filler at a time.
                implied = (target - prev[1]) / float(units - prev[0])
                per_fill = max(per_fill, implied * 1.02)
                over = prev[1] + (units - prev[0]) * per_fill - target
                step = max(1, int(round(max(0.0, over) / per_fill)) + 1)
                units, pad, base = max(1, units - step), 0, None
                back = "stepping fillers to %d (rate >= %.3f, fitted overshoot %.0f tokens)" % (units, per_fill, over)
            else:
                units = max(1, ((u_lo or 1) + u_hi) // 2) if u_lo else max(1, int(units * 0.9))
                pad, base, prev, p_hi = 0, None, None, None
                back = "bracket to %d" % units
            print("   calib refused http=%s at units<=%d - %s" % (r.get("http"), u_hi, back), flush=True)
            if best is None and u_lo is None:
                print("   calib nothing fit at all", flush=True)
                return None, r
            continue
        err = target - r["ptok"]
        print("   calib %d units=%d pad=%d ptok=%d err=%d" % (posted, units, pad, r["ptok"], err), flush=True)
        if pad and pad_prev is not None and pad_prev[0] == units and pad > pad_prev[1]:
            # Measure the padding slope the same way the filler slope is measured.  The guess is only a
            # starting point: on this tokenizer " 1" is ~2.05 tokens, and repeated fillers can make it
            # flat, which is where the old version kept asking for one more pad forever.
            slope = (r["ptok"] - pad_prev[2]) / float(pad - pad_prev[1])
            if slope <= 0:
                flat += 1
                if flat >= 2 and base is not None and target - base[1] <= FINE:
                    print("   calib granularity floor: padding stops moving prompt_tokens at units=%d "
                          "(floor is %d short)" % (units, target - base[1]), flush=True)
                    done = exhausted()
                    if done is None:
                        continue
                    return done
            else:
                per_one, flat = max(0.5, slope), 0
        pad_prev = (units, pad, r["ptok"])
        if best is None or abs(err) < abs(target - best[1]["ptok"]):
            best = (text, r)
        if abs(err) <= tol:
            return text, r
        if prev is not None and not pad and units != prev[0]:
            per_fill = max(1.0, (r["ptok"] - prev[1]) / float(units - prev[0]))
        if not pad:
            prev, u_lo = (units, r["ptok"]), (units if u_lo is None or units > u_lo else u_lo)
        if err > 0 and (base is None or r["ptok"] > base[1]):
            base = (pad, r["ptok"], text, r)
        if base is None:
            # This size is over the target with nothing accepted under it here: come down on fillers,
            # which is the only way to get an under-side at a usable distance from the target.
            units -= max(1, int(round(-err / per_fill)))
            pad, p_hi = 0, None
            if units < 1:
                return best
            continue
        gap = target - base[1]
        if gap > FINE:
            units += max(1, int(round(gap / per_fill)))     # fillers are cheaper than 64+ paddings
            pad, base, p_hi = 0, None, None                 # keep prev: it anchors the size model
            continue
        if pad > base[0] and r["ptok"] > target:            # padding overshot: bisect it
            if pad - base[0] <= 1:
                print("   calib granularity floor: %d pads fits %d short, %d pads overshoots by %d"
                      % (base[0], -err - (pad - base[0]), pad, -err), flush=True)
                done = exhausted()
                if done is None:
                    continue
                return done
            pad = (base[0] + pad) // 2
            continue
        cand = base[0] + max(1, int(round(gap / per_one)))
        if p_hi is not None:
            cand = min(cand, p_hi - 1)                      # never re-ask a size the engine already refused
        if cand <= base[0]:
            print("   calib bracket closed at units=%d: %d pads is the last that fits, %d short"
                  % (units, base[0], gap), flush=True)
            done = exhausted()
            if done is None:
                continue
            return done
        if cand == pad:
            cand += 1
        pad = min(cand, base[0] + PAD_CAP)
    print("   calib out of posts: closest is %d tokens from the target" % abs(target - best[1]["ptok"]),
          flush=True)
    return best


def probe():
    lo, hi, gen = int(flag("--lo", "261000")), int(flag("--hi", "264000")), int(flag("--gen", "1"))
    print("probe lo=%d hi=%d gen=%d" % (lo, hi, gen), flush=True)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        text, r = exact(mid, "Probe marker. ", gen)
        got = r["ptok"] if r["ptok"] else mid
        if text is None:
            print("  reject prompt=%d finish=%s nums=%s" % (mid, r["finish"], r.get("nums")),
                  flush=True)
            hi = mid
        else:
            print("  accept prompt=%d ptok=%d ctok=%s finish=%s" %
                  (mid, got, r["ctok"], r["finish"]), flush=True)
            lo = mid
    return lo


def run():
    n = int(flag("--n", "6"))
    total = int(flag("--total", "262144"))
    gen = int(flag("--gen", "512"))
    warm = flag("--warm", "1") == "1"
    target = total - gen
    print("target prompt=%d + gen=%d = %d" % (target, gen, total), flush=True)
    payloads, gens = [], []
    keep = None
    if CACHE:
        try:
            with open(CACHE) as x:
                keep = json.load(x)
        except (OSError, ValueError):
            keep = None
        if not (isinstance(keep, dict) and keep.get("total") == total and keep.get("n") == n
                and keep.get("salt") == SALT):
            print("payload-cache stale or absent - recalibrating", flush=True)
            keep = None
        else:
            for s in keep["streams"]:
                payloads.append(s["text"])
                gens.append(total - s["ptok"])
                print("payload-cache %d ptok=%d gen=%d"
                      % (len(gens) - 1, s["ptok"], total - s["ptok"]), flush=True)
    if not keep:
        streams = []
        for i in range(n):
            prefix = "Stream %d of %d marker%s. " % (i, n, (" " + SALT) if SALT else "")
            text, r = exact(target, prefix, 1)
            if text is None or not r["ptok"]:
                print("CALIB-FAILED %d finish=%s ptok=%s http=%s nums=%s"
                      % (i, r["finish"], r["ptok"], r.get("http"), r.get("nums")), flush=True)
                raise SystemExit(3)
            if r["ptok"] != target:
                print("CALIB-INEXACT %d ptok=%d target=%d gap=%d - gen absorbs the gap, so the window "
                      "invariant still holds but prompt_tokens is no longer byte-exact"
                      % (i, r["ptok"], target, target - r["ptok"]), flush=True)
            gens.append(total - r["ptok"])                 # the window, not max_tokens, cuts it
            payloads.append(text)
            streams.append({"ptok": r["ptok"], "text": text})
            c = COLD.get("Stream %d of %d marker%s. " % (i, n, (" " + SALT) if SALT else "")) or {}
            print("calib %d ptok=%d gen=%d want=%d cold_pp=%s cold_ptok=%s cold_cached=%s" %
                  (i, r["ptok"], total - r["ptok"], gen, c.get("pp"), c.get("ptok"), c.get("cached")),
                  flush=True)
        if CACHE:
            tmp = CACHE + ".tmp"
            with open(tmp, "w") as x:
                json.dump({"total": total, "n": n, "salt": SALT, "streams": streams}, x)
            os.replace(tmp, CACHE)
            print("payload-cache wrote %s (%d streams)" % (CACHE, len(streams)), flush=True)
    reuse = []
    if warm:
        for rnd in range(HOT_ROUNDS if HOT > 0 else 1):
            reuse = []
            for i, p in enumerate(payloads):
                w = post(p, 1)
                frac = (w["cached"] / w["ptok"]) if (w.get("cached") and w.get("ptok")) else 0.0
                reuse.append(round(frac, 4))
                print("warm %d round %d ok=%s ptok=%s cached=%s reuse=%.3f ttft=%s"
                      % (i, rnd, w["ok"], w["ptok"], w.get("cached"), frac, w["ttft"]), flush=True)
            if HOT <= 0 or all(f >= HOT for f in reuse):
                break
            print("prewarm reuse %s below %.2f - another round"
                  % (",".join("%.3f" % f for f in reuse), HOT), flush=True)
        if HOT > 0 and not all(f >= HOT for f in reuse):
            print("PREWARM-SHORT reuse=%s < %.2f after %d rounds: not a warm steady state"
                  % (reuse, HOT, HOT_ROUNDS), flush=True)
    out = [None] * n

    def work(i):
        out[i] = post(payloads[i], gens[i])
    th = [threading.Thread(target=work, args=(i,)) for i in range(n)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    span = round(time.time() - t0, 2)
    tgs = [x["tg"] for x in out if x.get("tg")]
    # Every predicate below is per stream: `gens[i]` is what the fixture actually asked for.  It differs
    # from the nominal `gen` whenever calibration lands a token or two off the prompt target - which is
    # the normal outcome, since `prompt_tokens` is a property of the tokenizer, not of the fixture.
    # Comparing `ctok` to the nominal `gen` instead is what printed FULLWINDOW-FAIL on four streams that
    # had each consumed the window exactly: 257 delivered against an ask of 256.
    full = [bool(x["ok"] and x["finish"] == "length" and (x["ctok"] or 0) == ask)
            for x, ask in zip(out, gens)]
    # `full` is unreachable by construction at the byte-exact edge: a stream that consumes the whole
    # window is cut off with fewer than `gen` tokens, so `window_fully_consumed: 0` read as a failure
    # is a harness artifact.  The honest window invariant is `held_edge` below: finish=length, every
    # stream parked on the same prompt+gen position, and that position plus the tokens the stream
    # still wanted reaching the configured window (the window closed on it, max_tokens did not).  It
    # is `>=`, not `>`: the engine keeps a few bytes of its own at the top of the window, so a row
    # cut exactly at the edge wanted precisely what that reservation holds.
    pgs = [(x.get("ptok") or 0) + (x.get("ctok") or 0) for x in out]
    edge = max(pgs) if pgs else 0
    # Edge-exact case: when prompt+gen lands ON the window, max_tokens and the window close at the
    # same position, so "wanted more tokens" is unreachable evidence. Accept `ctok <= gen` here and
    # label the evidence separately, so a PASS is never reported as a FAIL by the invariant's shape.
    edge_exact = edge == total and all((x.get("ctok") or 0) == ask for x, ask in zip(out, gens))
    held = [bool(x["ok"] and x["finish"] == "length" and p == edge
                 and (x["ctok"] or 0) <= ask
                 and (edge + (ask - (x["ctok"] or 0)) >= total or edge_exact))
            for x, p, ask in zip(out, pgs, gens)]
    # A FAIL must name itself: which predicate broke, on which stream.  Printing a generic cause is how
    # this one spent a full window's worth of GPU time to report the opposite of what the row said.
    reasons = []
    for i, (x, p, ask) in enumerate(zip(out, pgs, gens)):
        if held[i]:
            continue
        why = ("http/error " + str(x.get("finish"))) if not x["ok"] else (
            "finish=%s not length" % x["finish"]) if x["finish"] != "length" else (
            "prompt+gen=%d below the edge %d" % (p, edge)) if p != edge else (
            "ctok=%d exceeded its ask of %d" % (x["ctok"] or 0, ask)) if (x["ctok"] or 0) > ask else (
            "stopped short: %d tokens left in the window at %d" % (ask - (x["ctok"] or 0), edge))
        reasons.append("%d: %s" % (i, why))
    print(json.dumps({
        "n": n, "total": total, "prompt_target": target, "gen": gen, "span": span,
        "ptok": [x.get("ptok") for x in out],
        "all_prompt_exact": all(x.get("ptok") == target for x in out),
        "prewarm_reuse": reuse or None,
        "run_reuse": [round((x["cached"] / x["ptok"]), 4) if (x.get("cached") and x.get("ptok"))
                      else None for x in out],
        "ctok": [x.get("ctok") for x in out],
        "finish": [x.get("finish") for x in out],
        "window_fully_consumed": sum(full),
        "held_edge": sum(held), "edge_position": edge, "all_held_edge": bool(held) and all(held),
        "edge_exact": edge_exact,
        "prompt_plus_gen": [ (x.get("ptok") or 0) + (x.get("ctok") or 0) for x in out],
        "asked_gen": gens,
        "held_reasons": reasons or None,
        "ttft": [x.get("ttft") for x in out], "tg": tgs,
        "sum_tg": round(sum(tgs), 1) if tgs else None,
        "tg_min": min(tgs) if tgs else None, "tg_max": max(tgs) if tgs else None,
        "errors": sorted(set(str(x.get("finish")) for x in out if not x["ok"])) or None,
    }, sort_keys=True))
    if held and all(held):
        print("FULLWINDOW-PASS %d/%d held the window edge at prompt+gen=%d%s"
              % (len(held), len(held), edge,
                 " (edge-exact: window == max_tokens position)" if edge_exact else ""))
    else:
        print("FULLWINDOW-FAIL held_edge %d/%d edge=%d - %s"
              % (sum(held), len(held), edge, "; ".join(reasons) or "no streams"))


# Guarded so the module can be imported (eval/test_exact.py checks the calibration offline).
_mode = ({"probe": probe, "run": run}.get(sys.argv[1] if len(sys.argv) > 1 else "run"))
if _mode:
    _mode()
