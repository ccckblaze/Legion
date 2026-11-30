#!/usr/bin/env python3
"""Re-rank a STRP expert profile: give one layer's pairs a share of the head.

Legion sizes each layer's VRAM expert slots by the profile's global pair ranking
(residency/policy.rs `allocate_slots_in`: the ranking is consumed front to back while
the device budget has room). A profile whose hot MTP layer sits at the tail leaves
that layer ~1 slot. This tool interleaves the boosted layer's pairs into the head so
they claim slots first, keeping the relative order of everything else. Placement only.

usage: boost-profile.py IN OUT --layer N --share 0.08
"""
import argparse
import struct
import sys


def read(path):
    b = open(path, "rb").read()
    if b[:4] != b"STRP":
        sys.exit("%s: no STRP header" % path)
    version, n_layers, n_expert, slots, n_ranked = struct.unpack_from("<5I", b, 4)
    if version != 1:
        sys.exit("%s: version %d" % (path, version))
    pairs = struct.unpack_from("<%dH" % (2 * n_ranked), b, 24)
    ranked = list(zip(pairs[0::2], pairs[1::2]))
    if len(b) != 24 + 4 * n_ranked + 4 * n_layers * n_expert:
        sys.exit("%s: unexpected length %d" % (path, len(b)))
    return n_layers, n_expert, ranked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("outp")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--share", type=float, default=0.08)
    a = ap.parse_args()
    n_layers, n_expert, ranked = read(a.inp)
    if not 0 <= a.layer < n_layers:
        sys.exit("layer %d outside 0..%d" % (a.layer, n_layers - 1))
    boost = [p for p in ranked if p[0] == a.layer]
    rest = [p for p in ranked if p[0] != a.layer]
    n = min(len(boost), max(1, int(round(a.share * len(rest)))))
    if len(boost) < n:
        sys.exit("layer %d has %d pairs, the share wants %d: lower --share"
                 % (a.layer, len(boost), n))
    head = rest[:n]
    tail = rest[n:]
    out = []
    for i, pair in enumerate(head):
        out.append(pair)
        out.extend(boost[(i * len(boost)) // n:((i + 1) * len(boost)) // n])
    out.extend(tail)
    if len(out) != len(ranked):
        sys.exit("lost pairs: %d vs %d" % (len(out), len(ranked)))
    table = [-1] * (n_layers * n_expert)
    for r, (l, e) in enumerate(out):
        table[l * n_expert + e] = r
    with open(a.outp, "wb") as f:
        f.write(b"STRP")
        f.write(struct.pack("<5I", 1, n_layers, n_expert, len(out), len(out)))
        for l, e in out:
            f.write(struct.pack("<2H", l, e))
        f.write(struct.pack("<%di" % len(table), *table))
    print("wrote %s: %d pairs, layer %d interleaved %d into the head's first %d"
          % (a.outp, len(out), a.layer, len(boost), n))


if __name__ == "__main__":
    main()
