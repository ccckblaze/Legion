#!/usr/bin/env python3
"""Scrape a Legion server's /metrics twice and report what the decode window is made of.

Deltas between two scrapes, so it reads a phase in flight: bytes by kind (dense weights,
experts from VRAM / from host, staged, KV from VRAM / from host tier), the seconds each phase
ran, and the same split per pipeline stage (which stage is busy, which one watches).

usage: mread.py [seconds] [--url U] [--key K]
"""
import re
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8090"
KEY = None
GAP = 20


def parse(text):
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"^(\w+)(\{.*\})?\s+([0-9.eE+-]+)$", line.strip())
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", float(m.group(3))
        lab = tuple(re.findall(r'(\w+)="([^"]*)"', labels))
        out[(name, lab)] = val
    return out


def scrape():
    req = urllib.request.Request(BASE.rstrip("/") + "/metrics")
    if KEY:
        req.add_header("Authorization", "Bearer " + KEY)
    return parse(urllib.request.urlopen(req, timeout=30).read().decode())


def get(s, name, **labels):
    want = tuple(sorted(labels.items()))
    tot = 0.0
    for (n, lab), v in s.items():
        if n != name:
            continue
        if all((k, val) in lab for k, val in want):
            tot += v
    return tot


def rows(s, name, group):
    out = {}
    for (n, lab), v in s.items():
        if n != name:
            continue
        key = dict(lab).get(group)
        if key is None:
            continue
        out[key] = out.get(key, 0.0) + v
    return out


def main():
    global BASE, KEY, GAP
    args = sys.argv[1:]
    if args and args[0].isdigit():
        GAP = int(args.pop(0))
    while args:
        if args[0] == "--url":
            BASE = args[1]
            del args[:2]
        elif args[0] == "--key":
            KEY = args[1]
            del args[:2]
    a = scrape()
    time.sleep(GAP)
    b = scrape()
    d = lambda name, **l: get(b, name, **l) - get(a, name, **l)

    print("== window (gap %.0f s) ==" % GAP)
    print("running=%d waiting=%d kv_blocks=%d/%d" % (
        get(b, "legion_engine_running"), get(b, "legion_engine_waiting"),
        get(b, "legion_engine_kv_blocks_used"), get(b, "legion_engine_kv_blocks_total")))
    acc = d("legion_engine_spec_accepted_tokens")
    drf = d("legion_engine_spec_draft_tokens")
    # acceptance is a delta pair; mean_accepted_length is an instantaneous gauge, not a counter.
    rate = 100.0 * acc / drf if drf else 0.0
    print("spec: draft=%d accepted=%d accept=%.1f%% mean_len_now=%.2f" % (
        drf, acc, rate, get(b, "legion_engine_spec_mean_accepted_length")))

    for ph in ("decode", "draft", "prefill"):
        secs = d("legion_engine_model_seconds", phase=ph)
        if secs <= 0:
            continue
        kinds = ["dense", "experts_device", "experts_host", "staged", "kv", "kv_host"]
        gb = {k: d("legion_engine_model_kind_bytes", phase=ph, kind=k) / 1e9 for k in kinds}
        tot = sum(gb.values()) or 1.0
        comp = d("legion_completion_tokens")
        print("-- %s: %.2f s of the gap, %.0f GB model bytes" % (ph, secs, tot))
        for k in kinds:
            print("     %-14s %9.1f GB  %5.1f%%  %7.1f GB/s" % (
                k, gb[k], gb[k] / tot * 100.0, gb[k] / secs))
        print("     link total %.1f GB/s (roofline per stage %.0f GB/s)" % (
            (gb["experts_host"] + gb["kv_host"] + gb["staged"]) / secs,
            get(b, "legion_engine_roofline_memory_gb_per_second", stage="0")))
        if ph == "decode" and comp:
            print("     GB per decoded token: %.2f (%.2f dense, %.2f host)" % (
                tot / comp, gb["dense"] / comp,
                (gb["experts_host"] + gb["kv_host"]) / comp))

    print("== per stage ==")
    busy = rows(b, "legion_engine_stage_busy_seconds", "stage")
    b0 = rows(a, "legion_engine_stage_busy_seconds", "stage")
    mb = rows(b, "legion_engine_stage_model_kind_bytes", "stage")
    m0 = rows(a, "legion_engine_stage_model_kind_bytes", "stage")
    for st in sorted(set(busy) | set(mb), key=lambda x: (len(x), x)):
        bs = busy.get(st, 0.0) - b0.get(st, 0.0)
        ms = mb.get(st, 0.0) - m0.get(st, 0.0)
        if bs <= 0 and ms <= 0:
            continue
        print("  stage %s busy %5.1f%%  %.0f GB  %.1f GB/s" % (
            st, bs / GAP * 100.0, ms / 1e9, ms / bs / 1e9 if bs > 0 else 0.0))


main()
