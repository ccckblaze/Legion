#!/usr/bin/env python3
"""The expert cache's post-restore ramp, read out of one boot log.

Numbers and labels only - never model text. A deep prompt lends the expert cache's VRAM; when the
step gets it back, the bounded host tier refills its RAM slots over the following steps. Both
LEGION_DEBUG_RAM_FILL_LAYERS and LEGION_DEBUG_RAM_FILL_SYNC change how long that ramp takes
without changing a single bit of output, so this is the ruler for that sweep, and for the
decode-band byte ledger (`decode_*_mib_per_ktok`) the same boot writes.

usage: rampread.py <log> [<log> ...]      # one block per log
       RAMP_AFTER=<substr>                 # anchor on the first line after a marker (default: the
                                           # first "expert cache refilled" at a step's start)
       RAMP_WINDOW=<s>                     # how far past the anchor to read (default 120)
"""
import os
import re
import sys
from datetime import datetime, timezone

TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+)Z")
STEP = re.compile(r"step_ms=([0-9.]+)")


def t0(line):
    m = TS.match(line)
    if not m:
        return None
    return datetime.fromisoformat(m.group(1)).replace(tzinfo=timezone.utc).timestamp()


def field(line, name):
    m = re.search(r"\b" + name + r"=(-?[0-9.]+)", line)
    return float(m.group(1)) if m else None


def scan(path):
    after = os.environ.get("RAMP_AFTER", "expert cache refilled")
    win = float(os.environ.get("RAMP_WINDOW", "120"))
    anchor = None
    rows = []
    for line in open(path, errors="ignore"):
        if anchor is None and after in line:
            anchor = t0(line)
            print(f"  anchor {line[:29]} {after}")
            continue
        if anchor is None or "expert cache, last" not in line:
            continue
        t = t0(line)
        if t is None or t - anchor > win:
            if t is not None and t - anchor > win:
                break
            continue
        row = {
            "s": t - anchor,
            "hit": field(line, "hit_rate"),
            "swaps": field(line, "swaps"),
            "dh": field(line, "decode_host_mib_per_ktok"),
            "dv": field(line, "decode_vram_mib_per_ktok"),
            "step": field(line, "step_ms"),
        }
        rows.append(row)
    return rows


def report(path):
    rows = scan(path)
    if not rows:
        print(f"== {path}: NO-RAMP (no anchor, or no periodic line inside the window)")
        return
    print(f"== {path}: {len(rows)} reports over {rows[-1]['s']:.0f} s")
    print("   t(s)  hit_rate   host_MiB/ktok  vram_MiB/ktok  host_share  swaps")
    prev = None
    auc = 0.0
    for r in rows:
        h = r["hit"]
        if h is None:
            continue
        dt = r["s"] - (prev[0] if prev else 0.0)
        auc += (1.0 - h) * dt
        prev = (r["s"], h)
        hs = None
        if r["dh"] is not None and r["dv"] is not None:
            tot = (r["dh"] or 0.0) + (r["dv"] or 0.0)
            hs = (r["dh"] or 0.0) / tot if tot else 0.0
        print(
            f"  {r['s']:6.1f}   {h:8.3f}   {r['dh'] if r['dh'] is not None else float('nan'):12.1f}"
            f"   {r['dv'] if r['dv'] is not None else float('nan'):12.1f}"
            f"   {hs if hs is not None else float('nan'):10.3f}   {int(r['swaps'] or 0):6d}"
        )
    first95 = next((r["s"] for r in rows if (r["hit"] or 0) >= 0.95), None)
    lo = min((r["hit"] for r in rows if r["hit"] is not None), default=0.0)
    print(
        f"  -> ramp floor hit={lo:.3f}; time to 0.95: "
        f"{'not reached in window' if first95 is None else f'{first95:.0f} s'}; "
        f"deficit {auc:.1f} s*(1-hit) [lower is a faster refill]"
    )


def main():
    for path in sys.argv[1:]:
        report(path)


if __name__ == "__main__":
    main()
