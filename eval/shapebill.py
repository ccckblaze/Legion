#!/usr/bin/env python3.11
"""Bucket the pipelined rounds by how many sequences share a group.

`LEGION_DEBUG_STEP_TIMING` logs a `piped round timing` line per sampled round: `seqs` (sequences in
the group), `rows` (the step's token rows: 1 + MTP drafts, per sequence), `round_ms`, and the byte
breakdown the round moved (`dense_gb`, `exp_dev_gb`, `exp_host_gb`, `kv_gb`).  The group's shape is
what `--pipeline-min-group` sets, and the dense term is what a wider group is supposed to amortize,
so the table reads bytes per *sequence* rather than per round: a group that amortizes shows the
dense term falling while `round_ms` rises by less.

The `decode window formation` buckets are summarized alongside: how many sampled steps ran as
groups, how many were a lone sequence, and which term vetoed the rest.

Usage: shapebill.py <seg.log> [...]
"""
import re
import statistics
import sys

ROUND = "piped round timing"
FORM = "decode window formation"


def pairs(line):
    return dict(re.findall(r"(\w+)=([0-9.eE+-]+)", line))


def main(paths):
    for path in paths:
        by = {}
        form = {}
        with open(path, errors="replace") as f:
            for ln in f:
                if ROUND in ln:
                    d = pairs(ln)
                    if float(d.get("submit_ms", 0)) <= 0:
                        continue
                    key = (int(float(d.get("seqs", 0))), bool(float(d.get("verify", 0))))
                    rows = by.setdefault(key, {"n": 0, "ms": [], "dense": [], "dev": [], "host": [],
                                              "kv": [], "inkv": [], "inf": [], "batch": []})
                    r = rows
                    r["n"] += 1
                    for k, dst in (("round_ms", "ms"), ("dense_gb", "dense"), ("exp_dev_gb", "dev"),
                                   ("exp_host_gb", "host"), ("kv_gb", "kv"), ("in_flight", "inf"),
                                   ("batch", "batch")):
                        r[dst].append(float(d.get(k, 0)))
                elif FORM in ln:
                    d = pairs(ln)
                    for k in ("veto_prefilling", "veto_lend", "veto_cache", "veto_geometry",
                              "veto_shape", "formed", "single_seq_steps", "subgroup_steps"):
                        form[k] = form.get(k, 0) + float(d.get(k, 0))
                    form["max"] = max(form.get("max", 0), float(d.get("max_decoding", 0)))
        print("== %s" % path)
        print("   seqs ver    n  round_ms  dense GB  +/seq  exp dev  exp host  in_fl  batch")
        for (seqs, ver), r in sorted(by.items()):
            n = r["n"]
            ms = statistics.mean(r["ms"])
            dense = statistics.mean(r["dense"])
            print("   %4d %-4s %4d %9.2f %10.3f %7.3f %9.3f %9.3f %6.1f %6.1f" % (
                seqs, "yes" if ver else "no", n, ms, dense, dense / max(seqs, 1),
                statistics.mean(r["dev"]), statistics.mean(r["host"]),
                statistics.mean(r["inf"]), statistics.mean(r["batch"])))
        if form:
            print("   formation: formed=%.0f lone=%.0f subgroup=%.0f veto pf/lend/cache/geom/shape="
                  "%.0f/%.0f/%.0f/%.0f/%.0f  max_decoding=%.0f" % (
                      form.get("formed", 0), form.get("single_seq_steps", 0),
                      form.get("subgroup_steps", 0), form.get("veto_prefilling", 0),
                      form.get("veto_lend", 0), form.get("veto_cache", 0),
                      form.get("veto_geometry", 0), form.get("veto_shape", 0), form.get("max", 0)))
        if not by:
            print("   (no sampled rounds: is LEGION_DEBUG_STEP_TIMING set in the boot?)")


main(sys.argv[1:])
