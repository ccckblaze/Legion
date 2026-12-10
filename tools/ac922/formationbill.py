"""Sum the engine's own decode-window formation bill over a boot.

`lm/pipe.rs:252` logs one INFO line per flushed window when `LEGION_DEBUG_STEP_TIMING>0`, with the
reasons a group's window did not form and three outcome counts. The distinction that matters for the
rider question is the first term: `can = prefilling.is_empty() && !lend && can_pipe()`, so a single
prompt in flight stops every grouping - `veto_prefilling` counts the steps that lost their window
that way, `veto_shape` the ones that had too few rows to group anyway (one row decoding is not a
window, it is the machine's idle floor, and mixing the two is what made §69's numbers ambiguous).

    python3.11 formationbill.py /data/work/legion/logs/legion-4-....log
"""
import re
import sys

KEYS = ("veto_prefilling", "veto_lend", "veto_cache", "veto_geometry", "veto_shape", "formed",
        "starved_seq_steps", "single_seq_steps", "subgroup_steps", "max_decoding")
rows = []
for line in open(sys.argv[1], errors="ignore"):
    if "decode window formation" not in line:
        continue
    m = dict(re.findall(r"(\w+)=(\d+)", line))
    if m:
        rows.append({k: int(m.get(k, 0)) for k in KEYS})

if not rows:
    raise SystemExit("no formation lines: boot with LEGION_DEBUG_STEP_TIMING>0")

tot = {k: sum(r[k] for r in rows) for k in KEYS}
print(f"{len(rows)} flushed windows; steps: {tot['formed']} formed / {tot['single_seq_steps']} single"
      f" / {tot['subgroup_steps']} subgroup / {tot['starved_seq_steps']} starved")
lost = sum(tot[k] for k in KEYS[:6]) or 1
print("  vetoes (share of counted steps): " + "  ".join(
    f"{k.split('_', 1)[1]}={tot[k]}({tot[k] / lost * 100:.1f} %)" for k in KEYS[:5]))
hist = {}
for r in rows:
    hist[r["max_decoding"]] = hist.get(r["max_decoding"], 0) + 1
print("  windows by max rows decoding: " + "  ".join(
    f"{d}:{n / len(rows) * 100:.1f} %" for d, n in sorted(hist.items())))
# The claim worth making: of the steps that lost a window, how many had the rows to form one and
# were blocked only by a prompt or a lend (the fixable shapes), against the ones that had no rows.
blocked = [r for r in rows if r["max_decoding"] >= 2]
if blocked:
    b = {k: sum(r[k] for r in blocked) for k in KEYS}
    print(f"  windows with >=2 rows decoding ({len(blocked)} of {len(rows)}):"
          f" prefill-veto={b['veto_prefilling']} lend-veto={b['veto_lend']}"
          f" cache-veto={b['veto_cache']} shape={b['veto_shape']} formed={b['formed']}")
