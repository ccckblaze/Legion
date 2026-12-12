#!/usr/bin/env python3
"""Crash shape 2 of docs/ac922-q4-loop-adapter.md #34.1: a deep window revived, then held.

Boot1 died inside a lend; Boot2 died 33 s after a conv-tier revival with zero lends, in steady
decode, on a VMM high-segment address. Shape 1 (eval/lend-ladder.sh) only ever aimed at the first,
so F1 passed a gate that covered half the failure domain. Under LEGION_NVFP4_STAGE=1 the whole
staged-range lifetime is in play - swap refill, hydrate refill, restore after a lend - so the revival
arm has to be run beside the lend ladder before staging goes back into production.

What it does, at a depth that evicts: read stream A cold, push A out by reading B and C, revive A,
then hold the boot idle-but-alive for HOLD seconds reading the engine's own decode counters. PASS is
"the process is alive, no CUDA error, no panic, in every phase".

usage: stagehold.py [tag]   env: SH_URL SH_KEY SH_MODEL SH_WIN SH_HOLD SH_DEPTH
"""
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import coldstorm as cs

# `coldstorm.post` appends the route itself (`coldstorm.py:103`), so this has to be the base URL:
# carrying the suffix here asked for /v1/chat/completions/v1/chat/completions and 404'd every phase.
cs.URL = os.environ.get("SH_URL", "http://127.0.0.1:8097").rstrip("/")
cs.KEY = (os.environ.get("SH_KEY") or os.environ.get("LB_API_KEY")
          or sys.exit("set SH_KEY / LB_API_KEY - the lane key is not kept in the repository"))
MODEL = os.environ.get("SH_MODEL", "qwen3.8-flash-next-test")
cs.MODEL = MODEL  # `cs.post` builds the body from coldstorm's own global; a local here would be ignored
WIN = int(os.environ.get("SH_WIN", "262144"))
HOLD = int(os.environ.get("SH_HOLD", "90"))
DEPTH = int(os.environ.get("SH_DEPTH", "120000"))
LOG = os.environ.get("SH_LOG", "")
os.environ.setdefault("CS_IGNORE_EOS", "1")


def say(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def logcount(pat):
    if not LOG or not os.path.exists(LOG):
        return -1
    return int(subprocess.run(["bash", "-c", f"grep -ac '{pat}' {LOG}"],
                              capture_output=True, text=True).stdout.strip() or 0)


def alive():
    try:
        with urllib.request.urlopen(urllib.request.Request(
                cs.URL + "/health", headers=cs._hdrs()), timeout=5) as x:
            return x.status == 200
    except Exception:  # noqa: BLE001
        return False


def fire(stream, win, gen=64, label=""):
    res = {}
    t0 = time.time()
    cs.post(stream, win, gen, res)
    r = res.get(stream) or {}
    say(f"{label} stream={stream} ptok={r.get('ptok')} ctok={r.get('ctok')} "
        f"tg={r.get('tg')} span={r.get('span')}s err={str(r.get('err'))[:90]} "
        f"wall={round(time.time()-t0,1)}s")
    return not r.get("err")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "sh"
    b0 = logcount("CUDA error") , logcount("panicked")
    say(f"stagehold {tag}: win={WIN} hold={HOLD}s log={LOG or '(none)'} boot_err={b0} health={alive()}")
    phases = []
    # A: cold at full depth. B and C: same depth, different corpora - together they exceed the
    # conversation cache, so A's blocks go to the tier rather than staying resident.
    for i, lab in ((0, "A-cold"), (1, "B-evict"), (2, "C-evict")):
        ok = fire(i, WIN, 64, lab)
        phases.append((lab, ok, alive()))
        if not ok or not alive():
            break
    # Revive A: the read that produced Boot2's `hydrated blocks=3251 tokens=208064`, 33 s before its death.
    if all(p[1] and p[2] for p in phases):
        ok = fire(0, WIN, 64, "A-revive")
        phases.append(("A-revive", ok, alive()))
        # Decode a little more than one step's worth so the revived window is on the fast lane, then hold.
        if ok:
            fire(0, DEPTH, 128, "A-decode")
            t0 = time.time()
            dead_at = None
            while time.time() - t0 < HOLD:
                time.sleep(5)
                if not alive():
                    dead_at = round(time.time() - t0, 1)
                    break
            b1 = logcount("CUDA error"), logcount("panicked")
            say(f"hold {HOLD}s: dead_at={dead_at} log_err={b1} health={alive()} "
                f"expert_lends={logcount('expert cache lent')} restore={logcount('refilling')}")
            phases.append(("hold", dead_at is None and b1 == b0, alive()))
    print(json.dumps({"tag": tag, "phases": phases,
                      "verdict": "STAGEHOLD-PASS" if all(p[1] and p[2] for p in phases) and len(phases) == 5
                      else "STAGEHOLD-FAIL"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
