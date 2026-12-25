#!/usr/bin/env python3
"""Temporal reuse of QSA decode-step selections (`LEGION_DEBUG_QSA_SELDEC`).

Parses `<prefix>-dec.bin` (docs/ac922-qsa-window-prefetch-1226.md): records of
five I32 (call, rows, row, n_tok, n_seqs) then rows x row I32, each row a count
then that many ascending positions, -1 padded to the row width. Buckets the
stream by shape, and for each bucket reports, at lags of 1 and 2 records and
block sizes {1, 16, 64} (positions floored), the mean Jaccard and the mean
containment |A & B| / |B| over non-empty row pairs.

The layer cycle shows up as the lag with the maximal Jaccard (records rotate
per QSA layer within a step); compare at that lag for the same-layer adjacency.

Usage: qsa_seldec_reuse.py <prefix>-dec.bin [skip_bytes]
"""
import array
import sys
from collections import defaultdict


def records(path, skip=0):
    buf = open(path, "rb").read()[skip:]
    n = len(buf) // 4
    x = array.array("i")
    x.frombytes(buf[: n * 4])
    recs = []
    i = 0
    while i + 5 <= n:
        call, rows, row, n_tok, n_seqs = x[i : i + 5]
        if rows <= 0 or row <= 1 or rows > 65536 or row > 65536:
            i += 4
            continue
        body = i + 5 + rows * row
        if body > n:
            break
        base = i + 5
        sets = []
        good = True
        for r in range(rows):
            o = base + r * row
            c = x[o]
            if c < 0 or c > row - 1:
                good = False
                break
            sets.append(set(x[o + 1 : o + 1 + c]))
        if good:
            recs.append((rows, row, n_tok, n_seqs, sets))
        i = body
    return recs


def main():
    path = sys.argv[1]
    skip = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    recs = records(path, skip)
    print("records:", len(recs))
    buckets = defaultdict(list)
    for k, (rows, row, n_tok, n_seqs, sets) in enumerate(recs):
        buckets[(rows, row, n_tok, n_seqs)].append(sets)
    for key in sorted(buckets, key=lambda k: -len(buckets[k])):
        bl = buckets[key]
        rows, row, n_tok, n_seqs = key
        print("--- rows=%d row=%d n_tok=%d n_seqs=%d: %d recs" % (rows, row, n_tok, n_seqs, len(bl)))
        if len(bl) < 8:
            continue
        m = len(bl)
        for lag, blk in ((1, 1), (1, 16), (1, 64), (2, 16), (2, 64)):
            js = jn = cs = cn = 0
            for t in range(m - lag):
                for r in range(rows):
                    A = {p // blk for p in bl[t][r]}
                    B = {p // blk for p in bl[t + lag][r]}
                    if not A or not B:
                        continue
                    inter = len(A & B)
                    js += inter / len(A | B)
                    jn += 1
                    cs += inter / len(B)
                    cn += 1
            if jn:
                print(
                    "  lag=%d blk=%-3d n=%7d J=%.4f cov=%.4f"
                    % (lag, blk, jn, js / jn, cs / cn)
                )


main()
