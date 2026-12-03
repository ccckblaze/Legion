#!/usr/bin/env python3
"""Bill one production boot: how many streams ever shared a window, and what did it cost?

usage: prodbill.py <boot.log> [<boot.log> ...]

Aggregate speed is `seqs x 1/window_ms`, so the first question about a boot is not how fast a
step was but how many sequences stood in it. Legion logs the window at two sites with one shape:

  * `decode step timing`  - the whole-step path (one step per engine step)
  * `piped round timing`  - the pipelined path (groups of rows, overlapped)

`seqs` is the number of sequences in the window; `rows` counts the MTP verify rows those
sequences brought, so rows >= seqs always and rows alone says nothing about concurrency.
Both sites carry the same byte counters and the roofline, and `request done` gives one interval
per request whose seconds/prefill_seconds split it, which rebuilds the instantaneous mix.

Reads the log only; prints no model text.
"""
import re
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone

TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+)Z")
DONE = re.compile(
    r"request done.*?prompt_tokens=(\d+) cached_tokens=(\d+) completion_tokens=(\d+) queue_ms=([\d.]+)"
    r".*?seconds=([\d.]+) prefill_seconds=([\d.]+)(?: decode_tok_s=([\d.]+))?")
WIN = re.compile(r"(?:decode step timing step=(\d+)|piped round timing round=(\d+))")
MULT = re.compile(r"rows=(\d+)")
SEQS = re.compile(r"seqs=(\d+)")
GROUP = re.compile(r"group=(\d+)")
MS = re.compile(r"(?:step_ms|round_ms)=([\d.]+)")
BYTES = re.compile(r"dense_gb=([\d.]+) exp_dev_gb=([\d.]+) exp_host_gb=([\d.]+) staged_gb=([\d.]+)"
                   r" kv_gb=([\d.]+) kv_host_gb=([\d.]+)")
ROOF = re.compile(r"decode_mem_roofline_pct=([\d.]+) decode_link_gb_s=([\d.]+)")
KINDS = ("dense", "exp_dev", "exp_host", "staged", "kv", "kv_host")
# LEGION_DEBUG_STEP_TIMING=1 logs every 16th window at both sites.
EVERY = 16
EPOCH = datetime(1970, 1, 1, tzinfo=timezone(timedelta(0)))


def stamp(line):
    """The box runs an older Python without fromisoformat, so parse the stamp by hand."""
    m = TS.match(line)
    if m is None:
        return None
    s = m.group(1)
    base = datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")
    return base.replace(tzinfo=timezone(timedelta(0))).timestamp() + float("0." + s[20:])


def pct(sorted_vals, q):
    if not sorted_vals:
        return 0.0
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def bill(log):
    requests = []
    whole = 0                                   # windows on the whole-step path
    piped = 0                                   # windows on the pipelined path
    seqs_hist = Counter()                       # seqs -> sampled windows
    rows_hist = Counter()
    groups = Counter()                          # group= -> sampled windows
    ms_by_seqs = {}                             # seqs -> [window ms]
    bytes_sum = Counter()
    roof = []
    link = []
    lends = dev_lends = restores = spills = 0
    t_first = t_last = None
    samples = 0

    for line in open(log, errors="ignore"):
        t = stamp(line)
        if t is not None:
            t_first = t if t_first is None else min(t_first, t)
            t_last = t if t_last is None else max(t_last, t)
        if "request done" in line:
            m = DONE.search(line)
            if m and t is not None:
                v = [float(x) if x else 0.0 for x in m.groups()]
                requests.append((t, int(v[0]), int(v[1]), int(v[2]), v[4], v[5], v[6]))
            continue
        m = WIN.search(line)
        if m:
            is_piped = m.group(2) is not None
            piped += is_piped
            whole += not is_piped
            sm, rm = MS.search(line), MULT.search(line)
            if sm and rm:
                sq = SEQS.search(line)
                nseq = int(sq.group(1)) if sq else 1
                nrow = int(rm.group(1))
                seqs_hist[nseq] += 1
                rows_hist[nrow] += 1
                if is_piped:
                    g = GROUP.search(line)
                    if g:
                        groups[int(g.group(1))] += 1
                key = ("piped" if is_piped else "whole", nseq, nrow)
                ms_by_seqs.setdefault(key, []).append(float(sm.group(1)))
                samples += 1
            bm = BYTES.search(line)
            if bm:
                for name, val in zip(KINDS, bm.groups()):
                    bytes_sum[name] += float(val)
            rlm = ROOF.search(line)
            if rlm:
                roof.append(float(rlm.group(1)))
                link.append(float(rlm.group(2)))
        elif "lent to a long prompt" in line:
            lends += 1
        elif "expert cache lent device=" in line:
            dev_lends += 1
        elif "expert cache restored" in line:
            restores += 1
        elif "spill" in line:
            spills += 1

    wall = (t_last - t_first) if t_last and t_first else 0.0
    print("=" * 78)
    print(f"boot: {log}")
    print(f"wall {wall:.0f} s | requests {len(requests)} | long-prompt lends {lends} "
          f"({dev_lends} device lines, {restores} restores) | spill {spills}")
    print(f"windows: {whole + piped} sampled ({whole} whole-step, {piped} piped)"
          + ("  <- the pipelined path NEVER ran" if piped == 0 and whole else "")
          + ("  <- no window timing at all" if not whole and not piped else ""))
    if samples:
        tot = sum(seqs_hist.values())
        print("streams per window (seqs, sampled): " + ", ".join(
            f"seqs={k}: {v} ({100.0 * v / tot:.1f}%)" for k, v in sorted(seqs_hist.items())))
        print("verify rows per window (rows): " + ", ".join(
            f"rows={k}: {v}" for k, v in sorted(rows_hist.items())))
        if groups:
            print("piped groups seen: " + ", ".join(f"g{k}: {v}" for k, v in sorted(groups.items())))
        est_s = sum(sum(v) for v in ms_by_seqs.values()) / 1000.0 * EVERY
        print(f"est decode windows {samples * EVERY} | est window seconds {est_s:.0f} "
              f"({100.0 * est_s / max(1.0, wall):.1f}% of wall)")
        for k in sorted(ms_by_seqs):
            v = sorted(ms_by_seqs[k])
            path, nseq, nrow = k
            tg = 1000.0 / pct(v, 0.5) if v else 0.0
            print(f"  {path:5s} seqs={nseq} rows={nrow}: n={len(v):5d}"
                  f" | window_ms p50 {pct(v, 0.5):6.2f} p90 {pct(v, 0.9):6.2f}"
                  f" | >=1 tok/window {tg:5.1f} | streams x tok {tg * nseq:5.1f}")
        rs = sorted(roof)
        ls = sorted(link)
        print(f"roofline p50 {pct(rs, 0.5):.1f}% p90 {pct(rs, 0.9):.1f}% | "
              f"link p50 {pct(ls, 0.5):.1f} GB/s p90 {pct(ls, 0.9):.1f} GB/s")
        if bytes_sum:
            tot_b = sum(bytes_sum.values()) or 1.0
            print(f"bytes per window (GB summed over stages): " + ", ".join(
                f"{name} {bytes_sum[name] / samples:.3f} ({100.0 * bytes_sum[name] / tot_b:.1f}%)"
                for name in KINDS))

    def spans():
        for (t_end, p, c, ct, secs, pf, tg) in requests:
            d = max(0.0, secs - pf)
            if pf > 0:
                yield ("prefill", t_end - secs, t_end - d, p, ct)
            if d > 0:
                yield ("decode", t_end - d, t_end, p, ct)

    for kind in ("prefill", "decode"):
        events = []
        for (k, a, b, p, ct) in spans():
            if k == kind:
                events += [(a, 1), (b, -1)]
        if not events:
            continue
        events.sort()
        cur = 0
        hist = Counter()
        prev = events[0][0]
        for (t, delta) in events:
            if cur > 0:
                hist[cur] += t - prev
            cur = max(0, cur + delta)
            prev = t
        busy = sum(hist.values())
        print(f"{kind} band: {busy:.0f} s busy, wallclock concurrency "
              + ", ".join(f"{k}x {100.0 * d / busy:.0f}%" for k, d in sorted(hist.items())))
        if kind == "decode":
            # Time-weighted means: the honest aggregate is tokens produced over the interval the
            # machine was actually decoding, and over the whole boot (what a client sees).
            toks = sum(ct for (k, a, b, p_, ct) in spans() if k == "decode")
            weighted = 0.0
            for (n_, d) in hist.items():
                weighted += n_ * d
            print(f"  aggregate: {toks} completion tokens over {busy:.0f} s decoding band "
                  f"= {toks / max(busy, 1.0):.1f} tok/s; over {wall:.0f} s wall = "
                  f"{toks / max(wall, 1.0):.1f} tok/s")
            print(f"  mean streams decoding (time-weighted) = {weighted / max(busy, 1.0):.2f}")
    # tg by context depth: the shape of the spec-depth-stop gate.
    bands = ((0, 8192), (8192, 32768), (32768, 65536), (65536, 131072), (131072, 10 ** 9))
    if requests:
        print("by context depth (prompt_tokens): n | tg p50 | pp | spec")
        for (lo, hi) in bands:
            sel = [r for r in requests if lo <= r[1] < hi and r[6] > 0]
            if not sel:
                continue
            tg = sorted(r[6] for r in sel)
            prompt = sum(r[1] - r[2] for r in sel)
            pf = sum(r[5] for r in sel)
            print(f"  {lo // 1024}K-{hi // 1024 if hi < 10**9 else 'max'}K: n={len(sel):3d}"
                  f" | tg {pct(tg, 0.5):5.1f} | pp {prompt / max(1.0, pf):6.0f}"
                  f" | {'drafting' if sel[0][1] < 65536 else 'gate'}")
        deep = [r for r in requests if r[1] >= 100000]
        if deep:
            print(f"  deep total: n={len(deep)}, cold prefill "
                  f"{sum(r[5] for r in deep if r[2] == 0):.0f} s")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        bill(path)


# Depth prices the drafter: `--spec-depth-stop` turns MTP off past a context, so the tg-vs-depth
# curve *is* the gate's price. Append with prodbill-depths.py to keep the bill above short.
