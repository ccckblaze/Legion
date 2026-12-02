#!/usr/bin/env python3
"""Take flags out of a flag string, so an arm can undo what `lane.env` already exports.

An arm adds its delta by appending to `LEGION_EXTRA`, which cannot remove anything. Some deltas are
mutually exclusive with the production shape rather than merely overriding it: `--spec none` plus the
lane's `--spec-draft <file>` is a boot error (`--spec-draft needs --spec mtp|draft|eagle3|dflash|dspark`),
so the drafter path has to go, not be re-specified.

usage: dropflags.py <flags-to-drop> <flag-string>
A dropped flag also swallows its value, unless the next token is itself a flag.
"""
import sys

if len(sys.argv) != 3:
    sys.stderr.write(__doc__)
    sys.exit(2)

drop = set(sys.argv[1].split())
toks = sys.argv[2].split()
out = []
i = 0
while i < len(toks):
    if toks[i] in drop:
        i += 1
        if i < len(toks) and not toks[i].startswith("--"):
            i += 1
        continue
    out.append(toks[i])
    i += 1
print(" ".join(out))
