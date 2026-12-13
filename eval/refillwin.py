#!/usr/bin/env python3.11
"""refillwin.py <log ...> - what a lend/refill cycle costs, measured from timestamps.

The fix that makes the deep-window aggregate multiply is gated on the expert cache being intact:
a long prompt lends the cache's VRAM to the KV while it prefills, and while it is away the other
sequences fall back to one sample per step.  The engine already logs the cycle, so the window can
be measured before a patch is written.

Read the fields by name and you get the wrong answer, so this file does not:
  `expert cache restored, refilling ms=9.88` is the RESTORE CALL, not the refill - the refill runs
  afterwards, asynchronously, and its length is only visible as the span of the `ranked refill`
  lines it emits.
  `expert cache lent to a long prompt ms=159.9` is likewise the lend call, not how long the cache
  stayed away; that is the distance to the matching restore.
So every quantity here is a difference of two log timestamps.

  away_s      lend -> restore: the cache was gone for this long;
  refill_s    restore -> its last ranked-refill line (or, when the boot's log level did not print
              them, restore -> next lend, marked "+"), which is the cold stretch afterwards;
  waits       later lends held by `a lend waits for the restore's slot refill`;
  hit_rate    the value in the last window before the lend against the first after the refill,
              at the engine's own 512-step granularity (so it moves slowly on a quiet boot -
              "n/a" means no window landed inside the cycle, not that nothing changed);
  tg_inside   decode_tok_s of every request whose DECODE interval (done - tokens/rate, so the
              span is derived from the line's own numbers) overlaps the away window.  A cycle with
              none is not a missing sample: it means nothing was decoding while the cache was away.
"""
import datetime
import re
import statistics
import sys

TIME = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+)Z")
LEND = re.compile(r"expert cache lent to a long prompt ms=([0-9.]+)")
RESTORE = re.compile(r"expert cache restored, refilling ms=([0-9.]+)")
WAIT = re.compile(r"a lend waits for the restore's slot refill")
RANKED = re.compile(r"ranked refill with the experts routed to most")
HIT = re.compile(r"expert cache(?:, last \d+ logged steps)? hit_rate=([0-9.]+)")
# completion_tokens / decode_tok_s is the decode span: it closes against the line's own numbers,
# while seconds - prefill_seconds - queue_ms does not (seconds is measured from admission).
DONE = re.compile(r"request done\b.*?\bcompletion_tokens=(\d+).*?\bdecode_tok_s=([0-9.]+)")


def ts(line):
    m = TIME.match(line)
    return datetime.datetime.fromisoformat(m.group(1)).timestamp() if m else None


def events(path):
    out = []
    with open(path, errors="replace") as f:
        for line in f:
            t = ts(line)
            if t is None:
                continue
            for name, rx in (("lend", LEND), ("restore", RESTORE), ("wait", WAIT),
                             ("ranked", RANKED), ("hit", HIT), ("done", DONE)):
                m = rx.search(line)
                if m:
                    g = tuple(float(x) for x in m.groups())
                    out.append((name, t, g))
                    break
    return out


def cycles(ev):
    res, cur, last_hit = [], None, None
    for name, t, g in ev:
        if name == "lend":
            if cur:                      # a second lend before any restore: the first stayed open
                cur["away_end"] = cur["away_end"] or t
                res.append(cur)
            cur = {"lend": t, "lend_ms": g[0], "away_end": None, "restore": None,
                   "refill_last": None, "waits": 0, "hit_before": last_hit,
                   "hit_after": None, "tg": [], "open": True}
        elif name == "restore":
            if cur and cur["open"]:
                cur["away_end"] = t
                cur["restore"] = t
                cur["refill_last"] = t
                cur["open"] = False
            else:
                res.append({"lend": t, "lend_ms": None, "away_end": t, "restore": t,
                            "refill_last": t, "waits": 0, "hit_before": last_hit,
                            "hit_after": None, "tg": [], "open": False})
        elif name == "ranked" and cur:
            cur["refill_last"] = t
        elif name == "wait" and cur:
            cur["waits"] += 1
        elif name == "hit":
            last_hit = g[0]
            for c in res + ([cur] if cur else []):
                if c["hit_after"] is None and c["refill_last"] and t > c["refill_last"]:
                    c["hit_after"] = g[0]
        elif name == "done":
            toks, rate = g[0], g[1]
            if rate > 0 and toks > 0:
                for c in res + ([cur] if cur else []):
                    end = c["refill_last"] or c["away_end"]
                    if end and t - toks / rate <= end and t >= c["lend"]:
                        c["tg"].append(rate)
        if cur and not cur["open"] and cur["refill_last"] and t > cur["refill_last"] + 0.001 \
                and name in ("lend",):
            pass
    if cur:
        res.append(cur)
    # next-lend fallback for a refill whose ranked lines were never printed
    order = [c for c in res if c["restore"]]
    for a, b in zip(order, order[1:]):
        if b["lend"] > a["refill_last"]:
            a["next_lend"] = b["lend"]
    return res


def main():
    allc = []
    for path in sys.argv[1:]:
        ev = events(path)
        cs = cycles(ev)
        real = [c for c in cs if c["restore"]]
        print("== %s: %d lend lines, %d closed cycles, %d hit windows, %d finished requests"
              % (path.split("/")[-1], len([e for e in ev if e[0] == "lend"]), len(real),
                 len([e for e in ev if e[0] == "hit"]), len([e for e in ev if e[0] == "done"])))
        for c in real[-12:]:
            away = c["away_end"] - c["lend"] if c["away_end"] else None
            refill = c["refill_last"] - c["restore"]
            fb = c.get("next_lend")
            tag = "" if refill > 0.01 else "  (unobservable: no ranked-refill line)"
            if refill <= 0.01:
                refill = 0.0
            print("   away %7.1fs  refill %7.1fs%s  waits %d  hit %s -> %s  tg inside: %s"
                  % (away if away is not None else -1, refill, tag, c["waits"],
                     "%.3f" % c["hit_before"] if c["hit_before"] else "  -  ",
                     "%.3f" % c["hit_after"] if c["hit_after"] else "  -  ",
                     ", ".join("%.1f" % v for v in c["tg"][:3]) or "nothing decoded"))
        allc += real
    if allc:
        away = [c["away_end"] - c["lend"] for c in allc if c["away_end"]]
        ref = [c["refill_last"] - c["restore"] for c in allc
               if c["refill_last"] - c["restore"] > 0.01]
        tg = [v for c in allc for v in c["tg"]]
        print("== across %d cycles: away median %.1fs (p90 %.1f, max %.1f) | refill median %s "
              "(max %s) | cycles a later lend had to wait in %d | requests decoding inside %d "
              "(their tg median %s)"
              % (len(allc), statistics.median(away), sorted(away)[int(.9 * len(away)) - 1],
                 max(away),
                 "%.1fs" % statistics.median(ref) if ref else "not observable",
                 "%.1fs" % max(ref) if ref else "-",
                 len([c for c in allc if c["waits"]]), len(tg),
                 "%.1f tok/s" % statistics.median(tg) if tg else "-"))
        closed = sorted((c["lend"], c["away_end"]) for c in allc if c["away_end"])
        # Union, not sum: overlapping lends are one outage, not two.  The denominator is the span
        # between the first and the last lend of the boot, which is what the operator experiences.
        span = max(b for _, b in closed) - min(a for a, _ in closed)
        merged = []
        for a, b in closed:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        busy = sum(b - a for a, b in merged)
        print("   the cache was lent in %d merged windows covering %.0f s of the %.0f s this boot"
              " spanned between its first and last lend = %.1f%% of that span"
              % (len(merged), busy, span, 100.0 * busy / span if span else 0))
        print("   (refill length is NOT reported: at INFO the engine prints no per-refill progress"
              " line in these boots, and the next lend may be hours later, so idle time would be"
              " billed to the refill)")


if __name__ == "__main__":
    main()
