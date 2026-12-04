#!/usr/bin/env python3.11
"""R7 report: turn out/r7/<arm>/{arms.txt,notes.txt} into the sweep table.

Four axes per arm, all read from the same prompt bytes (AB_PAYLOAD_CACHE):
cold prefill 32K/122K, 4 x 262144 cold storm, 4 x 262144 all-warm, tg by depth.

Usage: python3.11 r7-report.py [ROOT]   (ROOT=/data/work/legion/out/r7)
"""
import json
import os
import re
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/data/work/legion/out/r7"
SECT_RE = re.compile(r"^--- (.*) ---")
PF_RE = re.compile(r"^N=\s*(\d+)\s+chunks=(\d+)\s+wall=\s*([\d.]+) s.*tok/s=\s*([\d.]+)")
TG_RE = re.compile(r"^(L\d+K-\w+)\s+toks=\d+.*tg=\s*([\d.]+)")
DET_RE = re.compile(r"^run \d+ ((?:[0-9a-f]{16} ){2,})")
CRASH_RE = re.compile(r"^crash-hits=(\d+)")
MIC_RE = re.compile(r"^ARGV-OK \S+ micro=(\d+)")


def parse(path):
    arm = {"prefill": [], "jsons": [], "sections": [], "tg": {}, "det": None,
           "crash": None, "micro": None, "warn": []}
    cur = ""
    if not os.path.exists(path):
        return arm
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        m = SECT_RE.match(line)
        if m:
            cur = m.group(1)
            arm["sections"].append(cur)
            continue
        if (m := PF_RE.match(line)):
            arm["prefill"].append((int(m.group(1)), int(m.group(2)),
                                    float(m.group(3)), float(m.group(4))))
        elif line.startswith("{"):
            try:
                arm["jsons"].append((cur, json.loads(line)))
            except json.JSONDecodeError:
                arm["warn"].append("bad json under " + cur)
        elif (m := TG_RE.match(line)):
            arm["tg"][m.group(1).split("-")[0]] = float(m.group(2))
        elif (m := DET_RE.match(line)):
            arm["det"] = m.group(1).split()[0]
    npath = os.path.join(os.path.dirname(path), "notes.txt")
    if os.path.exists(npath):
        for line in open(npath, errors="replace"):
            if (m := MIC_RE.match(line)):
                arm["micro"] = int(m.group(1))
            elif (m := CRASH_RE.match(line)):
                arm["crash"] = int(m.group(1))
    return arm


def fw(arm, want):
    """The fullwindow json whose section name contains `want`."""
    for sect, d in arm["jsons"]:
        if want.lower() in sect.lower():
            return d
    return None


def cell(v, fmt="{:>7.1f}"):
    return fmt.format(v) if isinstance(v, (int, float)) else "      n/a"


def engine_log(root, arm_name):
    """Counters read off the archived boot log, not off notes.txt.

    r7.sh's crash-hits greps the bare word `spill`, which three boot-time INFO lines
    match on every boot (memory plan's kv_spill_*, and "prompt buffers may spill into
    host memory"), so that number is boilerplate rather than events.  These are the
    event strings, taken from the 2026-12-03 crash boot that contained all of them.
    The formation line is kept whole: its interesting fields sit past column 150,
    which is where r7.sh cuts it.
    """
    path = os.path.join(root, arm_name, "boot.log")
    out = {"spill": 0, "stepfail": 0, "capped": 0, "lend": 0,
           "formation": None, "hit_rate": None}
    if not os.path.exists(path):
        return out
    for line in open(path, errors="replace"):
        if "step compute buffer spills into host memory" in line:
            out["spill"] += 1
        elif "batch step failed" in line:
            out["stepfail"] += 1
        elif "micro-chunks capped" in line:
            out["capped"] += 1
        elif "expert cache lent to a long prompt" in line:
            out["lend"] += 1
        elif "decode window formation" in line:
            out["formation"] = line.strip()
        elif "expert cache hit_rate" in line:
            out["hit_rate"] = line.strip()
    return out


def fields(line):
    return dict(re.findall(r"(\w+)=(\d+\.?\d*)", line or ""))


arms = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))
print("=" * 104)
print("R7  --long-pipeline-micro sweep   (4 cards, UD, production shape: groups4/min1, spec mtp, prefill-slots 2)")
print("=" * 104)
hdr = (f"{'arm':<8}{'micro':>6} | {'p32K':>7}{'p122K':>8} | {'coldC4':>8}{'span':>7} | "
       f"{'warmC4':>8}{'span':>7}{'reuse':>7} | {'8K':>6}{'32K':>6}{'65K':>6} | "
       f"{'spill':>5}{'fail':>5}{'lend':>5}{'cap':>4} {'det':>10}")
print(hdr)
print("-" * len(hdr))
rows = {}
for a in arms:
    arm = parse(os.path.join(ROOT, a, "arms.txt"))
    rows[a] = arm
    pf = {min(40000, 999999): None}
    p32 = next((x for x in arm["prefill"] if x[0] < 60000), None)
    p122 = next((x for x in arm["prefill"] if x[0] >= 60000), None)
    cold, warm = fw(arm, "cold storm"), fw(arm, "all-warm")
    arm["log"] = engine_log(ROOT, a)
    lg = arm["log"]
    print(f"{a:<8}{str(arm['micro'] or '?'):>6} | "
          f"{cell(p32[3] if p32 else None)}{cell(p122[3] if p122 else None)} | "
          f"{cell(cold.get('sum_tg') if cold else None)}{cell(cold.get('span') if cold else None)} | "
          f"{cell(warm.get('sum_tg') if warm else None)}{cell(warm.get('span') if warm else None)}"
          f"{cell(warm.get('run_reuse') if warm else None, '{:>7.2f}')} | "
          f"{cell(arm['tg'].get('L008K'), '{:>6.1f}')}{cell(arm['tg'].get('L032K'), '{:>6.1f}')}"
          f"{cell(arm['tg'].get('L065K'), '{:>6.1f}')} | "
          f"{lg['spill']:>5}{lg['stepfail']:>5}{lg['lend']:>5}{lg['capped']:>4} "
          f"{str(arm['det'] or '?'):>10}")

print("=" * 104)
print("\nWindow invariant per arm (prompt+gen must be exactly the 262144 edge):")
for a in arms:
    arm = rows[a]
    for sect, d in arm["jsons"]:
        pp = d.get("prompt_plus_gen")
        bad = [x for x in (pp or []) if x != 262144]
        print(f"  {a:<8} {sect[:26]:<28} held_edge={d.get('held_edge')} "
              f"edge_exact={d.get('edge_exact')} off_edge={len(bad)} "
              f"errors={d.get('errors')} tg={d.get('tg')}")
        if d.get("prewarm_reuse") is not None:
            print(f"           prewarm_reuse={d.get('prewarm_reuse')} run_reuse={d.get('run_reuse')}")

print("\nVerdicts:")
w = [(a, rows[a]) for a in arms if fw(rows[a], "all-warm")]
if w:
    best = max(w, key=lambda kv: fw(kv[1], "all-warm").get("sum_tg") or 0)
    c = fw(best[1], "all-warm")
    print(f"  best all-warm C4: {best[0]} sum_tg={c.get('sum_tg')} "
          f"(anchor to beat: calib4 A1 = 97.8, all-warm, gen 512)")
p = [(a, rows[a]) for a in rows if rows[a]["prefill"]]
if p:
    bb = max(p, key=lambda kv: max(x[3] for x in kv[1]["prefill"]))
    print(f"  best cold prefill: {bb[0]} "
          f"{max(x[3] for x in bb[1]['prefill']):.0f} tok/s "
          f"(author record at micro 3072: 6271-8085)")
cs = [a for a in arms if rows[a]["log"]["spill"] or rows[a]["log"]["stepfail"]]
print(f"  arms with a step-buffer spill or a failed batch step: {cs if cs else 'none'}")
dead = [a for a in arms if rows[a]["log"]["lend"] and not rows[a]["log"]["capped"]]
print(f"  arms that lent the cache without ever capping the micro: {dead if dead else 'none'}"
      "   (anatomy #64: on Qwen long_step is empty, so long_micro_cap cannot fire)")

print("\nDecode-window formation, billed by veto (the engine's own counter, pipe.rs:192):")
print("  prefilling = a prompt in flight, lend/cache = the expert cache borrowed,"
      " geometry = stage/TP shape, shape = groups did not divide")
print(f"  {'arm':<8}{'formed':>8}{'prefilling':>12}{'veto_lend':>11}{'veto_cache':>12}"
      f"{'geometry':>10}{'shape':>7}{'starved':>9}{'single':>8}")
for a in arms:
    f = fields(rows[a]["log"]["formation"])
    if not f:
        print(f"  {a:<8}  (no formation line: never two decode rows at once)")
        continue
    print(f"  {a:<8}{f.get('formed', 0):>8}{f.get('veto_prefilling', 0):>12}"
          f"{f.get('veto_lend', 0):>11}{f.get('veto_cache', 0):>12}"
          f"{f.get('veto_geometry', 0):>10}{f.get('veto_shape', 0):>7}"
          f"{f.get('starved_seq_steps', 0):>9}{f.get('single_seq_steps', 0):>8}")
print("\n  Reading: pipe.rs:251 is `can = prefilling.is_empty() && !self.lent && can_pipe()`, so a")
print("  window cannot exist while any prompt is being read.  veto_prefilling dominating formed")
print("  is the rider mechanism, counted rather than inferred; if micro moves it, the sweep found")
print("  a second-order effect (bigger chunks, fewer steps, a shorter storm in which to be starved).")
