#!/usr/bin/env python3
"""qsa_reuse.py <file> [file ...] [--block 64] [--kpool 4] [--n-tok N] [--caps a,b,c]

How much of a step's sparse selection did the step before it already hold? The go/no-go
measurement for a tiered KV cache (refs/MFlashKV's premise: with reuse high enough the KV a decode
step reads can live one tier down and be prefetched, because the same rows come back).

Files:
  * `LEGION_DEBUG_QSA_DEC` output (`QSAD`: one record a small step's attention call), and
  * `LEGION_DEBUG_QSA_SEL=...,keep=` output (`<prefix>-<call>.bin`: one prompt step's rows).

Both hold selection rows: a count, then that many token positions ascending (a pool's members, then
the token's own tail). A row's last position is its token's own position, so rows group into
sequences and the calls of one step (one per sparse layer) group into a step by shape.

Granularities: token positions, pools (`--kpool` tokens, the indexer's unit) and KV blocks
(`--block` tokens, what a tier moves). `--n-tok` gives the tokens a sequence for prompt files, whose
rows carry no shape; `--caps` lists the LRU working sets, in the unit being reported.
"""
import argparse
import collections
import os
import struct

LAGS = (1, 2, 4, 8)
WINDOWS = (1, 2, 4, 8, 16, 32)


def read_dec(path):
    """The records of a `LEGION_DEBUG_QSA_DEC` file: (call, n_tok, n_seqs, rows of positions)."""
    with open(path, "rb") as f:
        b = f.read()
    off, out = 8, []
    while off + 40 <= len(b):
        call, rows, row, n_tok, n_seqs = struct.unpack_from("<5Q", b, off)
        off += 40
        lists = []
        for _ in range(rows):
            (c,) = struct.unpack_from("<I", b, off)
            off += 4
            c = min(c, row - 1)
            lists.append(list(struct.unpack_from("<%di" % c, b, off)) if c else [])
            off += 4 * c
        out.append((call, n_tok, n_seqs, lists))
    return out


def read_sel(path):
    """The rows of a `LEGION_DEBUG_QSA_SEL` keep file, as one call of one sequence."""
    with open(path, "rb") as f:
        b = f.read()
    rows, row = struct.unpack_from("<2i", b, 0)
    x = list(struct.unpack("<%di" % (rows * row), b[8:8 + 4 * rows * row]))
    lists = []
    for r in range(rows):
        c = min(max(x[r * row], 0), row - 1)
        lists.append(x[r * row + 1:r * row + 1 + c])
    return [(0, rows, 1, lists)]


def steps_of(records, unit, n_tok_hint):
    """The calls grouped into steps, each a list of (sequence, position, set) rows."""
    out, prev = [], None
    for call, n_tok, n_seqs, lists in records:
        key = (n_tok, n_seqs, tuple(sorted((l[-1] if l else -1) for l in lists)))
        tok = max(n_tok or n_tok_hint or len(lists), 1)
        rows = [(i // tok, l[-1], frozenset(p // unit for p in l))
                for i, l in enumerate(lists) if l]
        if prev == key and out:
            out[-1].append(rows)
        else:
            out.append([rows])
            prev = key
    return out


def series(steps):
    """The three series a tier design has to be read in.

    `toks[seq]`: the union a step's layers need at one token - what one sequence's attention reads.
    `stps[seq]`: the union a step needs, the same thing summed over its drafted tokens.
    `lays[(layer, seq)]`: one layer's own set, token by token. Merging the layers into one set is
    what a pool shared across layers would hold, but it also charges a layer for rows another layer
    picked and no layer reads on its own, so a reuse rate read off the merged series is a floor, not
    the number. Both are printed; the decision is read off the per-layer one.
    """
    toks, stps = collections.defaultdict(list), collections.defaultdict(list)
    lays = collections.defaultdict(list)
    for step in steps:
        by = collections.defaultdict(lambda: collections.defaultdict(set))
        for i, rows in enumerate(step):
            per = collections.defaultdict(lambda: collections.defaultdict(set))
            for seq, pos, s in rows:
                by[seq][pos] |= s
                per[seq][pos] |= s
            for seq in sorted(per):
                for pos in sorted(per[seq]):
                    lays[(i, seq)].append(frozenset(per[seq][pos]))
        for seq in sorted(by):
            for pos in sorted(by[seq]):
                toks[seq].append(frozenset(by[seq][pos]))
            stps[seq].append(frozenset().union(*by[seq].values()))
    return toks, stps, lays


def containment(sets, lag):
    return [len(a & b) / len(a) for a, b in zip(sets[lag:], sets) if a]


def lru(sets, cap):
    hits = misses = 0
    seen = collections.OrderedDict()
    for s in sets:
        for k in sorted(s):
            if k in seen:
                del seen[k]
                hits += 1
            else:
                misses += 1
            seen[k] = None
            while len(seen) > cap:
                seen.popitem(last=False)
    return hits, misses


def pct(v):
    s = sorted(v)
    return (100 * sum(v) / len(v), 100 * s[len(s) // 2], 100 * s[len(s) // 10]) if v else (
        float("nan"),) * 3


def report(label, unit, steps, caps, bytes_per_token):
    toks, stps, lays = series(steps)
    print(f"  {label} ({unit} token{'s' if unit > 1 else ''}), {len(stps)} sequence(s), "
          f"{max((len(s) for s in stps.values()), default=0)} step(s)")
    for name, seqs in (("step", stps), ("token", toks)):
        if name == "token" and all(len(s) == len(stps[k]) for k, s in seqs.items()):
            continue
        for lag in LAGS:
            v = [x for s in seqs.values() for x in containment(s, lag)]
            if v:
                m, med, p10 = pct(v)
                print(f"    {name} lag {lag}: kept {m:6.2f}%  median {med:6.2f}%  p10 {p10:6.2f}%"
                      f"  n={len(v)}")
    sizes = [len(x) for s in stps.values() for x in s]
    if sizes:
        print(f"    a step's sequence needs {sum(sizes) / len(sizes):7.1f} units, deduplicated "
              f"across its layers = "
              f"{sum(sizes) / len(sizes) * unit * bytes_per_token / 2**20:5.2f} MiB")
    for cap in caps:
        h = m = 0
        for s in stps.values():
            a, b = lru(s, cap)
            h, m = h + a, m + b
        if h + m:
            print(f"    LRU {cap:>7} units ({cap * unit * bytes_per_token / 2**30:5.2f} GiB):"
                  f" {100 * h / (h + m):6.2f}% hits ({h}/{h + m})")
    n_layers = len({k[0] for k in lays})
    if n_layers > 1:
        # The same numbers read one layer at a time: a tier would hold a layer's rows, and a layer
        # is charged only for what it asks for.
        print(f"    per layer ({n_layers} sets a step), unmerged:")
        for lag in LAGS:
            v = [x for s in lays.values() for x in containment(s, lag)]
            if v:
                m, med, p10 = pct(v)
                print(f"      lag {lag}: kept {m:6.2f}%  median {med:6.2f}%  p10 {p10:6.2f}%"
                      f"  n={len(v)}")
        sizes = [len(x) for s in lays.values() for x in s]
        if sizes:
            print(f"      a layer's token needs {sum(sizes) / len(sizes):7.1f} units = "
                  f"{sum(sizes) / len(sizes) * unit * bytes_per_token / 2**20:7.2f} MiB, "
                  f"x{n_layers} = {sum(sizes) / len(sizes) * unit * bytes_per_token * n_layers / 2**20:7.2f}"
                  " MiB a step")
        for cap in caps:
            h = m = 0
            for s in lays.values():
                a, b = lru(s, cap)
                h, m = h + a, m + b
            if h + m:
                print(f"      LRU {cap:>7} units a layer "
                      f"({cap * unit * bytes_per_token * n_layers / 2**30:5.2f} GiB over {n_layers}):"
                      f" {100 * h / (h + m):6.2f}% hits ({h}/{h + m})")
    universe = 0
    for lst in lays.values():
        for x in lst:
            if x:
                universe = max(universe, max(x))
    if universe:
        print(f"    the sequence spans {universe + 1} units "
              f"({(universe + 1) * unit * bytes_per_token / 2**30:5.2f} GiB), so a cap at or above it"
              f" is residency, not caching")
    for w in WINDOWS:
        cover = []
        for s in stps.values():
            hist = collections.deque(maxlen=w)
            for need in s:
                if need:
                    have = set().union(*hist) if hist else set()
                    cover.append(len(need & have) / len(need))
                hist.append(need)
        if cover:
            print(f"    tier holding the last {w:>2} step(s): {100 * sum(cover) / len(cover):6.2f}%"
                  f" covered")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--block", type=int, default=64, help="tokens in a KV block (KV_BLOCK)")
    ap.add_argument("--kpool", type=int, default=4, help="tokens in an indexer pool")
    ap.add_argument("--n-tok", type=int, default=0, help="tokens a sequence, for prompt files")
    ap.add_argument("--caps", default="1024,4096,16384", help="LRU sizes, in units")
    ap.add_argument("--bytes-per-token", type=float, default=1056.0,
                    help="KV bytes a token in ONE layer (qwen4: 19200 over 48 = 400)")
    args = ap.parse_args()
    caps = [int(c) for c in args.caps.split(",")]
    for path in args.files:
        with open(path, "rb") as f:
            magic = f.read(4)
        records = read_dec(path) if magic == b"QSAD" else read_sel(path)
        rows = sum(len(l) for _, _, _, ls in records for l in ls)
        shapes = collections.Counter((r[1], r[2]) for r in records)
        print(f"{os.path.basename(path)}: {len(records)} calls, {rows} rows; shapes "
              f"(tokens a step, sequences) "
              f"{', '.join(f'{k} x{v}' for k, v in shapes.most_common(4))}")
        for label, unit in (("tokens", 1), ("pools", args.kpool),
                            ("blocks", args.block)):
            report(label, unit, steps_of(records, unit, args.n_tok), caps, args.bytes_per_token)


if __name__ == "__main__":
    main()
