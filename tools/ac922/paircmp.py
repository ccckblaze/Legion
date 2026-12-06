#!/usr/bin/env python3.11
"""Pair two eval_runner dumps by item key and report what the difference is made of.

`eval_runner.py` reshuffles LCB per process, so only runs booted together share an item set.
This tool refuses to compare anything else: it fails loudly when the key sets differ, prints the
per-item flips (the only signal a paired arm has), and reports headroom so a tie on a saturated
panel is not mistaken for a tie on a hard one."""
import json
import sys


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = r.get("key")
            if key is None:
                continue
            rows[str(key)] = {
                "hit": bool(r.get("hit")),
                "ctok": r.get("ctok"),
                "elapsed": r.get("elapsed"),
                "error": r.get("error"),
            }
    return rows


def rate(n, d):
    return "n/a" if not d else f"{100.0 * n / d:.1f}%"


def main():
    if len(sys.argv) != 4:
        print(__doc__)
        print("usage: paircmp.py TASK A.jsonl B.jsonl", file=sys.stderr)
        return 2
    task, pa, pb = sys.argv[1:4]
    A, B = load(pa), load(pb)
    shared = sorted(set(A) & set(B))
    print(f"task={task} A={len(A)} B={len(B)} shared={len(shared)}")
    if not shared or len(shared) != len(A) or len(shared) != len(B):
        print("SET-DIFF: the two arms did not run the same items; no paired reading is available.")
        print("  A only:", [k for k in A if k not in B][:5])
        print("  B only:", [k for k in B if k not in A][:5])
        return 1
    ha = {k for k in shared if A[k]["hit"]}
    hb = {k for k in shared if B[k]["hit"]}
    both, ea, eb = ha & hb, sorted(ha - hb), sorted(hb - ha)
    errs = [k for k in shared if A[k]["error"] or B[k]["error"]]
    print(f"  A hits {len(ha)}/{len(shared)} = {rate(len(ha), len(shared))}"
          f"   B hits {len(hb)}/{len(shared)} = {rate(len(hb), len(shared))}")
    print(f"  both {len(both)}  A-only {len(ea)}  B-only {len(eb)}  errors {len(errs)}")
    print(f"  paired flips: A-only={ea}  B-only={eb}")
    print(f"  headroom: A fails {len(shared) - len(ha)}, B fails {len(shared) - len(hb)}"
          f"  (a saturated panel cannot show a gain)")
    da = sum(A[k]["elapsed"] or 0 for k in shared)
    db = sum(B[k]["elapsed"] or 0 for k in shared)
    ta = sum(A[k]["ctok"] or 0 for k in shared)
    tb = sum(B[k]["ctok"] or 0 for k in shared)
    if da and db and ta and tb:
        print(f"  tok/s A={ta / da:.1f} B={tb / db:.1f} ratio={ta / da * db / tb:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
