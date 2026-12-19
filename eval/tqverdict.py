#!/usr/bin/env python3.11
"""tier-TQ quality pair -> one verdict table.  Reads f5/tqgatep/<arm>/(det|needle|prime|live|size|park).

The pair is designed so the OFF arm is the control for the revive path itself: a disk round-trip
with the codec off must reproduce the pre-eviction greedy continuation byte for byte.  Anything the
v-tq4 arm then differs on is the codec's declared lossy-V debt, not a port fault.
"""
import json, os, re, sys

D = sys.argv[1] if len(sys.argv) > 1 else "/data/work/legion/f5/tqgatep"
ARMS = [a for a in ("poff", "ptq") if os.path.isdir(os.path.join(D, a))]
def cells(p):
    out = {}
    if not os.path.exists(p): return out
    for ln in open(p):
        ln = ln.strip()
        if not ln.startswith("{"): continue
        r = json.loads(ln); out[r["L"]] = r
    return out
def first_diff(a, b):
    if a == b: return "identical"
    n = min(len(a), len(b))
    i = next((k for k in range(n) if a[k] != b[k]), n)
    return "first byte differs at %d/%d" % (i, max(len(a), len(b)))

print("arm  det_same  acc  NIAH   revive hashes (prime -> live)              tier MiB  file sizes")
for a in ARMS:
    p = os.path.join(D, a)
    det = open(os.path.join(p, "det.txt")).read() if os.path.exists(os.path.join(p, "det.txt")) else ""
    same = all(json.loads(m.group(1))["det_same"] for m in re.finditer(r"DET\d (\{.*\})", det)) if det else "-"
    acc = re.findall(r'"acc_pass": (\d+)', det)
    nd = open(os.path.join(p, "needle.txt")).read() if os.path.exists(os.path.join(p, "needle.txt")) else ""
    n3 = re.findall(r"(\d)/3 ok", nd)
    pr, lv = cells(os.path.join(p, "prime.txt")), cells(os.path.join(p, "live.txt"))
    hs = " ".join("L%d:%s" % (k, "SAME" if k in lv and lv[k]["h"] == pr[k]["h"] else
                              ("MISS" if k not in lv else "DIFF")) for k in sorted(pr))
    sz = open(os.path.join(p, "size.txt")).read().split("\n") if os.path.exists(os.path.join(p, "size.txt")) else []
    files = " ".join(x.strip() for x in sz[1:3])
    print("%-5s %-9s %-4s %-6s %-46s %-8s %s" % (
        a, same, (acc[0] + "/6") if acc else "-", (n3[0] + "/3") if n3 else "-", hs,
        sz[0] if sz else "-", files))

# the two cross-arm reads the ticket is about
if len(ARMS) == 2:
    off, tq = (os.path.join(D, x) for x in ARMS)
    for f, what in (("prime.txt", "pre-eviction (disk write path)"), ("live.txt", "post-revive (read path)")):
        A, B = cells(os.path.join(off, f)), cells(os.path.join(tq, f))
        if A and B:
            line = "  %-26s" % (f.replace(".txt", "") + " off-vs-tq:")
            for k in sorted(A):
                line += " L%d %s;" % (k, "same" if k in B and B[k]["h"] == A[k]["h"] else "DIFF")
            print(line)
    SA, SB = cells(os.path.join(off, "prime.txt")), cells(os.path.join(tq, "size.txt"))
