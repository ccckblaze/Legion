#!/usr/bin/env python3
"""Read batch 5 in one pass: shape, the spill gate, what the bigger chunk cost in VRAM, the mix probe.

usage: b5-read.py [arm ...]     (default: the four B5-* arms)

Why one script: the arm's aggregate is meaningless without the two lines that say what it traded -
`kv_vram_tokens` (a bigger step buffer is charged against the KV pool) and `free_mib` (how close the
boot ran to the wall that killed 4096). Python 3.6 on the box: no f-strings, no walrus.
"""
import json
import os
import re
import sys

OUT = "/data/work/legion"
ARMS = sys.argv[1:] or ["B5-m1024", "B5-m2048", "B5-m2048nr", "B5-bump"]

NUM = re.compile(r"([a-z_0-9]+)=(-?\d+)")
LIST = re.compile(r"([a-z_0-9]+)=\[([^\]]*)\]")


def plan_line(path):
    for line in open(path, errors="replace"):
        if "memory plan part=CUDA0" in line:
            return line
    return ""


def buffers(path):
    for line in open(path, errors="replace"):
        if "step compute buffers" in line:
            return line
    return ""


def rows(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path, errors="replace"):
        line = line.strip()
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


for arm in ARMS:
    bf = os.path.join(OUT, arm + ".bootfacts")
    lg = os.path.join(OUT, arm + ".log")
    ladder = os.path.join(OUT, arm + ".ladder.jsonl")
    if not os.path.exists(bf):
        print("%-12s NO BOOTFACTS (arm did not run?)" % arm)
        continue
    p = {k: v for k, v in NUM.findall(plan_line(bf))}
    b = {k: v for k, v in LIST.findall(buffers(bf))}
    free = b.get("free_mib") or ""
    long_mib = b.get("long_mib", "?")
    storms = [r for r in rows(ladder) if "agg" in r and "mode" not in r]
    mixes = [r for r in rows(ladder) if r.get("mode")]
    agg = [r.get("agg") for r in storms if r.get("agg")]
    wall = [r.get("wall") for r in storms if r.get("wall")]
    errs = sum(r.get("errs", 0) or 0 for r in storms)
    spill = http500 = fatal = "-"
    if os.path.exists(lg):
        text = open(lg, errors="replace").read().lower()
        spill = text.count("unified memory") + text.count("out of vram for a step") + text.count("spill")
        http500 = len(re.findall(r" 500\b", text))
        fatal = text.count("illegal memory access") + text.count("cuda error")
    print("%-12s kv_vram=%s expert=%s compute=%s free=[%s] long_mib=[%s]" % (
        arm, p.get("kv_vram_tokens", "?"), p.get("expert_cache_mib", "?"),
        p.get("compute_mib", "?"), free, long_mib))
    print("%-12s storms=%d agg=%s wall=%s errs=%d gate: spill=%s http500=%s cudaerr=%s" % (
        "", len(storms),
        ",".join("%.1f" % a for a in agg) or "-",
        ",".join("%.0f" % w for w in wall) or "-",
        errs, spill, http500, fatal))
    for m in mixes:
        print("%-12s mix %-7s wall=%s agg=%s tg=%s long=%s" % (
            "", m.get("mode"), m.get("wall"), m.get("agg"),
            ",".join(str(x) for x in (m.get("tg_list") or [])),
            json.dumps(m.get("long")) if m.get("long") else "-"))
