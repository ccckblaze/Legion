import re, sys
# billsum.py - integrate the engine's own decode-window formation bill over a phase.
# Every Worker::step_piped with waiting sequences and no window charges one step to the term that
# said no (src/engine/lm/pipe.rs:139-176); the line is emitted at most once a second.
# `single_seq_steps` = nothing to group (workload), `subgroup_steps` = >=2 waiting but the shape
# rule refused (the only case a configuration change can fix).
pat = re.compile(r"^(\S+)\s+INFO decode window formation\s+(.*)$")
KEYS = ["veto_prefilling", "veto_lend", "veto_cache", "veto_geometry", "veto_shape",
        "formed", "starved_seq_steps", "single_seq_steps", "subgroup_steps"]
def nums(rest):
    return {k: float(v) for k, v in re.findall(r"(\w+)=([\d.]+)", rest)}
rows = []
for line in open(sys.argv[1], errors="replace"):
    m = pat.match(line.rstrip())
    if not m:
        continue
    ts, rest = m.groups()
    t = int(ts[11:13]) * 3600 + int(ts[14:16]) * 60 + int(ts[17:19]) + float("0" + ts[19:22])
    rows.append((t, nums(rest)))
if not rows:
    sys.exit("no formation bill lines")
def seg(lo, hi):
    w = [d for t, d in rows if lo <= t <= hi]
    if not w:
        print("%s:%s: no lines" % (lo, hi))
        return
    agg = {k: sum(d.get(k, 0.0) for d in w) for k in KEYS}
    mx = max(d.get("max_decoding", 0) for d in w)
    steps = agg["veto_prefilling"] + agg["veto_lend"] + agg["veto_cache"] \
        + agg["veto_geometry"] + agg["veto_shape"] + agg["formed"]
    print("  lines=%d charged_steps=%d formed=%d (%.0f%%) veto_prefilling=%d veto_lend=%d "
          "veto_cache=%d veto_geometry=%d veto_shape=%d (single=%d subgroup=%d) starved=%d "
          "max_decoding=%d" % (
              len(w), steps, agg["formed"], 100.0 * agg["formed"] / max(1, steps),
              agg["veto_prefilling"], agg["veto_lend"], agg["veto_cache"], agg["veto_geometry"],
              agg["veto_shape"], agg["single_seq_steps"], agg["subgroup_steps"],
              agg["starved_seq_steps"], mx))
print("span %.0f s, %d bill lines total" % (rows[-1][0] - rows[0][0], len(rows)))
for arg in sys.argv[2:]:
    lo, hi = arg.split(":")
    print("%s:" % arg)
    seg(float(lo), float(hi))
