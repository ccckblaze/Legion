import json, sys
# nvslice.py <file> <t0> <t1> <out> - keep the samples whose epoch t is in [t0, t1].
# Needed because nvsamp.py took its output from NV_OUT (fixed by 12-14 06:0x); a run whose target
# was ignored appended into f6/nvsamp.jsonl, and the segments are separable by timestamp.
rows = [json.loads(l) for l in open(sys.argv[1])]
t0, t1, out = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
sel = [r for r in rows if t0 <= r["t"] <= t1]
with open(out, "w") as f:
    for r in sel:
        f.write(json.dumps(r) + "\n")
print("%s: %d rows, %.0f s" % (out, len(sel), (sel[-1]["t"] - sel[0]["t"]) if len(sel) > 1 else 0))
