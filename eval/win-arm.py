#!/usr/bin/env python3
"""One boot's decode-window ledger: warm ladder at full step timing, then the per-step read-out.

The window is the only warm aggregate lever left (AC922 #459.23 priced step_ms(n) = 28.6 + (n-1) x
5.9 ms off per-row averages, whose co-rows 1-2 buckets straddle storm boundaries and cannot be
trusted). This boots bin-winstat, which logs every decode-only window, fires the same seeded warm
corpora the other arms used, and prints the per-step distribution: milliseconds, rows, device bytes
against the roofline and the host link. Expect ~7,500 decode lines for a 5-storm ladder.

Needs the 4 cards: fw-ladder.sh refuses to boot while an engine is live, so production has to be
stopped first (`legion-lane.sh 4 stop`) and restored after (`legion-lane.sh 4 restart`).

usage: python3 win-arm.py [cards] [seed]
"""
import os
import subprocess
import sys

cards = sys.argv[1] if len(sys.argv) > 1 else "4"
seed = sys.argv[2] if len(sys.argv) > 2 else "20261202"
arm = "HA-winstat"
env = dict(os.environ,
           LD_ARM=arm, LD_CARDS=cards, LD_SEQ="4 4 4 1 4",
           LD_TIER="/data/cache/conv-tier-fw",
           LD_BIN="/data/work/legion/bin-winstat",
           LD_TIMING="3", CS_SEED=seed)
rc = subprocess.call(["bash", "/data/work/legion-src-tier/eval/fw-ladder.sh"], env=env)
print("ladder rc=%d" % rc)
log = "/data/work/legion/%s.log" % arm
if os.path.exists(log):
    subprocess.call(["python3", "/data/work/legion-src-tier/eval/winstats.py", log, "68.5"])
    subprocess.call(["python3", "/data/work/legion-src-tier/eval/tgbyrows.py", log])
