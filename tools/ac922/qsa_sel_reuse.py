#!/usr/bin/env python3
"""Step-to-step reuse of QSA selections, from `LEGION_DEBUG_QSA_SEL=<p>,decode`.

The cold-tier KV ladder project's go/no-go measurement (docs/ac922-cold-tier-kv-ladder.md):
the reuse verdict is what a window-head prefetch could cover, so it must hold across the
whole decode run, not on a few sample steps.

Records (`<prefix>-dec.bin`, little-endian I32s): tag 0x71736431, call, n_tok, n_seqs,
rows, row, then rows x row cells: each row is a count then that many positions ascending.

Usage:
  qsa_sel_reuse.py <dec.bin> [--block 64] [--layers N] [--pool 256,1024] [--per-layer]

Prints the layer-period verdict, per-block-size retention (what a prefetch of the previous
step's blocks would hit), and LRU pool miss rates at the given working-set sizes.
"""
import argparse
import struct
import sys
from collections import OrderedDict

MAGIC = 0x71736431


def load(path):
    """The rows in call order: (positions tuple, n_tok, n_seqs, call) per record."""
    b = open(path, "rb").read()
    out = []
    i = 0
    n = len(b)
    while i + 4 <= n:
        m = struct.unpack_from("<i", b, i)[0]
        if m != MAGIC:
            i += 4
            continue
        _, call, n_tok, n_seqs, rows, row = struct.unpack_from("<6i", b, i)
        i += 24
        if row <= 0 or i + 4 * rows * row > n:
            break
        v = struct.unpack_from("<%di" % (rows * row), b, i)
        i += 4 * rows * row
        c = max(0, min(v[0], row - 1))
        out.append((tuple(v[1 : 1 + c]), n_tok, n_seqs, call))
    return out


def reuse_series(row_sets):
    """|S_t & S_{t-1}| / |S_t| for a list of sets, skipping empty steps."""
    out = []
    prev = None
    for s in row_sets:
        if not s:
            continue
        if prev is not None:
            out.append(len(s & prev) / max(1, len(s)))
        prev = s
    return out


def jaccard_series(row_sets):
    out = []
    prev = None
    for s in row_sets:
        if not s:
            continue
        if prev is not None:
            out.append(len(s & prev) / max(1, len(s | prev)))
        prev = s
    return out


def lru_miss(steps, W):
    """Blocks a per-layer LRU pool of W would still fetch: (looked up, missed)."""
    pool = OrderedDict()
    tot = miss = 0
    for s in steps:
        for blk in s:
            tot += 1
            if blk in pool:
                pool.move_to_end(blk)
            else:
                miss += 1
                pool[blk] = None
                if len(pool) > W:
                    pool.popitem(last=False)
    return tot, miss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--block", type=int, default=64, help="block size in tokens")
    ap.add_argument("--layers", type=int, default=0, help="calls per step (0: detect)")
    ap.add_argument("--pool", default="256,1024", help="LRU working sets, blocks per layer")
    ap.add_argument("--per-layer", action="store_true")
    a = ap.parse_args()

    recs = [r for r in load(a.path) if r[1] == 1 and r[2] == 1]
    if len(recs) < 40:
        print("too few single-stream decode rows:", len(recs))
        sys.exit(1)
    sets = [frozenset(p // a.block for p in r[0]) for r in recs]

    L = a.layers
    if not L:  # autocorrelation: the same layer's successive steps overlap most
        best, L = -1.0, 1
        for p in range(1, min(129, len(sets) // 2)):
            sc = [
                len(x & y) / max(1, len(x | y))
                for x, y in zip(sets[p:], sets[:-p])
                if x and y
            ]
            m = sum(sc) / max(1, len(sc))
            if m > best:
                best, L = m, p
    print(f"records {len(recs)}  layer period {L}  block {a.block} tokens")

    per = {l: sets[l::L] for l in range(L)}
    ret, jac = [], []
    for l in range(L):
        r = reuse_series(per[l])
        j = jaccard_series(per[l])
        ret += r
        jac += j
        if a.per_layer and r:
            print(
                f"  layer {l:3d} n={len(r):4d} retain {sum(r)/len(r)*100:5.1f}% "
                f"jac {sum(j)/len(j)*100:5.1f}%"
            )
    if not ret:
        print("no consecutive same-layer pairs")
        sys.exit(1)
    ret.sort()
    print(
        "step-to-step: retain mean %.1f%% p10 %.1f%% min %.1f%% | jaccard mean %.1f%%"
        % (
            sum(ret) / len(ret) * 100,
            ret[int(len(ret) * 0.10)] * 100,
            ret[0] * 100,
            sum(jac) / len(jac) * 100,
        )
    )

    avg_blocks = sum(len(s) for s in sets) / len(sets)
    print(f"mean distinct blocks per row: {avg_blocks:.1f}")
    for W in (int(x) for x in a.pool.split(",")):
        tot = miss = 0
        for l in range(L):
            t, m = lru_miss(per[l], W)
            tot += t
            miss += m
        print(f"LRU pool {W:5d} blocks/layer: miss {miss / max(1, tot) * 100:5.1f}%")


if __name__ == "__main__":
    main()
