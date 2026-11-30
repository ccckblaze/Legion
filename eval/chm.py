#!/usr/bin/env python3
"""chm.py <clk|read|write> <seconds> [--dry]  : per-socket per-channel memory bandwidth probe.

Uses the POWER9 Nest MBA PMU (one instance per memory channel per chip).
Counts are unit-ambiguous on this kernel, so this tool reports ABSOLUTE counts
and PER-CHANNEL SHARE; share is what answers the interleaving question.
"""
import subprocess, sys, re, collections

EV = {"clk": "CLK_CYC", "read": "READ_BYTES", "write": "WRITE_BYTES"}
mode = sys.argv[1] if len(sys.argv) > 1 else "read"
sec = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
dry = "--dry" in sys.argv

args = ["perf", "stat", "-a", "--per-socket", "-x", ","]
for i in range(8):
    args += ["-e", "nest_mba%d_imc/PM_MBA%d_%s/" % (i, i, EV[mode])]
args += ["sleep", str(int(sec))]
print("CMD:", " ".join(args))
if dry:
    sys.exit(0)

proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
_out, err = proc.communicate()
rows = collections.defaultdict(dict)          # socket -> chan -> count
for line in (err or "").splitlines():
    f = line.split(",")
    if len(f) < 5 or not f[0].startswith("S"):
        continue
    sock, ev, val = f[0], f[4], f[2]
    m = re.search(r"PM_MBA(\d)_", ev)
    if not m:
        continue
    rows[sock][int(m.group(1))] = float(val)

print("\n%s per-channel counts/s over %.0fs  (MBA = one memory channel)" % (mode, sec))
for sock in sorted(rows):
    ch = rows[sock]
    tot = sum(ch.values())
    act = [c for c in sorted(ch) if ch[c] > 0]
    print("  %s  active channels: %d -> %s" % (sock, len(act), act))
    print("     total %14.0f /s" % (tot / sec))
    print("     " + "  ".join("M%d:%6.0f(%4.1f%%)" % (c, ch[c] / sec,
          (100.0 * ch[c] / tot) if tot else 0.0) for c in sorted(ch)))
if not rows:
    print("  (no data)", (err or "")[:400])
