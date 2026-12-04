import json, os, re, sys
root = "/data/work/legion/out/r8"
TAGS = ["T2048", "P32", "S4", "T1024"]
def load(p):
    try: return open(p, errors="replace").read()
    except OSError: return ""
def lastjson(txt):
    out = None
    for line in txt.splitlines():
        if line.startswith("{"):
            try: out = json.loads(line)
            except ValueError: pass
    return out
def blocks(txt):
    """split arms.txt on the '--- ' headers"""
    parts, cur, name = {}, None, "?"
    for line in txt.splitlines():
        if line.startswith("--- "):
            name = line[4:].strip(); parts[name] = []
        elif name in parts: parts[name].append(line)
    return parts
rows = []
for tag in TAGS:
    arms = load(os.path.join(root, tag, "arms.txt"))
    notes = load(os.path.join(root, tag, "notes.txt"))
    boot = load(os.path.join(root, tag, "boot.log"))
    if not arms: rows.append((tag, "not started")); continue
    b = blocks(arms)
    pf = [l for l in b.get("cold prefill 32768 / 122880 (lone),", []) if "tok/s=" in l] \
         or [l for l in b.get("cold prefill 32768 / 122880 (lone) ---", []) if "tok/s=" in l]
    pfs = re.findall(r"tok/s=\s*([0-9.]+)", " ".join(pf))
    cold = warm = None
    for name, lines in b.items():
        j = lastjson("\n".join(lines))
        if not j: continue
        if name.startswith("4 x 262144 cold"): cold = j
        elif name.startswith("4 x 262144 all-warm"): warm = j
    tgl = re.findall(r"L(\d+)K-cold.*tg=\s*([0-9.]+)", arms)
    spill = boot.count("spills into host memory device=")
    fail = len(re.findall(r"batch step failed|status 500", boot))
    det = len(set(re.findall(r"^(?:run \d )?([0-9a-f]{16})", arms, re.M)))
    form = re.findall(r"veto_prefilling=(\d+) veto_lend=(\d+) veto_cache=(\d+) veto_geometry=(\d+) veto_shape=(\d+) formed=(\d+) starved_seq_steps=(\d+)(?:.*?single_seq_steps=(\d+).*?subgroup_steps=(\d+).*?max_decoding=(\d+))?", boot)
    agg = [int(x[0]) for x in form]; af = [int(x[5]) for x in form]
    rows.append(dict(tag=tag, pp=(pfs[0] if pfs else "-"), pp122=(pfs[1] if len(pfs) > 1 else "-"),
                     cold_span=cold and cold["span"], cold_sum=cold and cold["sum_tg"],
                     cold_tg=cold and cold["tg"], cold_reuse=cold and cold["run_reuse"],
                     warm_reuse=warm and [round(x, 4) if x else x for x in warm["prewarm_reuse"]],
                     warm_sum=warm and warm["sum_tg"], warm_tg=warm and warm["tg"],
                     tg=tgl, spill=spill, fail=fail, det_uniq=det,
                     formed=sum(af), prefill_veto=sum(int(x[0]) for x in form),
                     shape=sum(int(x[4]) for x in form)))
for r in rows:
    print("=" * 78)
    if isinstance(r, tuple): print(r[0], r[1]); continue
    print("%s  coldPP32K=%s  coldPP122K=%s" % (r["tag"], r["pp"], r["pp122"]))
    print("  cold C4 : span=%s sum_tg=%s tg=%s reuse=%s" % (r["cold_span"], r["cold_sum"], r["cold_tg"], r["cold_reuse"]))
    print("  warm C4 : reuse=%s sum_tg=%s tg=%s" % (r["warm_reuse"], r["warm_sum"], r["warm_tg"]))
    print("  tg      : %s  det_uniq=%s spill=%s stepfail=%s" % (r["tg"], r["det_uniq"], r["spill"], r["fail"]))
    print("  form    : prefilling=%s shape=%s formed=%s" % (r["prefill_veto"], r["shape"], r["formed"]))
