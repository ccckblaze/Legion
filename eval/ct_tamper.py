#!/usr/bin/env python3
"""ct_tamper.py <tier-dir> <action:report|stranded|orphan>

Reproduce the two shapes the AC922 production tier actually carried, on a directory whose
engine is STOPPED:

  stranded - pick one manifest block entry, truncate its blob to 90% (a writer killed mid
             rename), and rewrite the entry's `bytes` to the truncated length so the file
             still attests its own key. The engine then passes `read_verified` and dies in
             `conv_hydrate_block`, which is exactly the pre-fix abort.
  orphan   - write a file under blocks/<shard>/ that no manifest entry names.
  report   - print the counts the fix is supposed to expose.

Manifest shards are keyed by the first byte of the chain hash, so shard order is NOT park order
and an entry's position says nothing about its depth in a conversation. Nothing here may pretend
otherwise: the tool reports which chain it cut, and the gate asserts what is true regardless of
where in a chain the hole sits (see ct-integrity.sh).
"""
import json, glob, os, sys, hashlib, random

d = sys.argv[1]
action = sys.argv[2] if len(sys.argv) > 2 else "report"


def shards():
    return sorted(glob.glob(os.path.join(d, "manifest-*.json")))


def report():
    n = sizes = 0
    byt = {}
    for sh in shards():
        m = json.load(open(sh))
        for e in m.get("blocks", []):
            n += 1
            p = os.path.join(d, "blocks", e["chain"][:2], e["chain"] + ".bin")
            if os.path.exists(p):
                s = os.path.getsize(p)
                byt[(e["sig"]["block_bytes"], s)] = byt.get((e["sig"]["block_bytes"], s), 0) + 1
            else:
                byt[(e["sig"]["block_bytes"], -1)] = byt.get((e["sig"]["block_bytes"], -1), 0) + 1
    print("entries=%d distinct (sig.block_bytes, file_size)=%s" % (n, byt))
    named = set()
    for sh in shards():
        for e in json.load(open(sh)).get("blocks", []) + json.load(open(sh)).get("states", []):
            named.add(e["chain"])
    files = []
    for sub in ("blocks", "states"):
        for shard in glob.glob(os.path.join(d, sub, "*")):
            for f in glob.glob(os.path.join(shard, "*.bin")):
                files.append(os.path.basename(f)[:-4])
    orph = [f for f in files if f not in named]
    print("files=%d named=%d orphans=%d" % (len(files), len(named), len(orph)))
    return n, byt, orph


def pick_entry():
    # A uniform choice over every block entry in the tier, not "a random entry of the first
    # shard that has any": the first shard by name is whichever chain happens to hash low, and
    # on the AC922 fixture that was the engine's own warmup chain, so the gate cut a hole at
    # depth 3 of a chain every later request shares and then reported a healthy engine as broken.
    pool = []
    for sh in shards():
        m = json.load(open(sh))
        for i in range(len(m.get("blocks", []))):
            pool.append((sh, i))
    if not pool:
        raise SystemExit("no block entries to tamper with")
    sh, i = random.choice(pool)
    return sh, json.load(open(sh)), i


def stranded():
    random.seed(7)
    sh, m, i = pick_entry()
    e = m["blocks"][i]
    p = os.path.join(d, "blocks", e["chain"][:2], e["chain"] + ".bin")
    raw = open(p, "rb").read()
    cut = len(raw) - (len(raw) // 10) - (len(raw) % 64)
    open(p, "wb").write(raw[:cut])
    body = open(p, "rb").read()
    e["bytes"] = len(body)
    e["key"] = hashlib.sha256(body).hexdigest()
    tmp = sh + ".tmp"
    open(tmp, "w").write(json.dumps(m))
    os.rename(tmp, sh)
    print("TAMPER stranded chain=%s shard=%s file=%s bytes=%d sig.block_bytes=%d"
          % (e["chain"], os.path.basename(sh), p, len(body), e["sig"]["block_bytes"]))


def orphan():
    shard = os.environ.get("CT_ORPHAN_SHARD", "a7")
    os.makedirs(os.path.join(d, "blocks", shard), exist_ok=True)
    name = "%s0deadbeef0000000000000000000000000000000000000000000000" % shard
    p = os.path.join(d, "blocks", shard, name + ".bin")
    with open(p, "wb") as f:
        f.write(b"\x5a" * (1 << 20))
    print("TAMPER orphan path=%s size=%d" % (p, 1 << 20))


if action == "report":
    report()
elif action == "stranded":
    stranded()
    report()
elif action == "orphan":
    orphan()
    report()
else:
    raise SystemExit("unknown action")
