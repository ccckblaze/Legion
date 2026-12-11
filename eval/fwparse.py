import re, glob, os, sys
pat = re.compile(r'"%s": (\[[^\]]*\]|[0-9.]+)')
for p in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "f6/fw4-*.fw")):
    t = open(p, errors="ignore").read()
    m = re.search(r"\{.*all_held_edge.*\}", t, re.S)
    tag = os.path.basename(p)
    if not m:
        last = [x[:110] for x in t.strip().split("\n")[-2:]]
        print(tag, "NO-JSON", last)
        continue
    d = m.group(0)
    vals = {}
    for k in ("sum_tg", "span", "tg", "ttft", "ctok", "wall", "held_edge"):
        mm = pat.search(d.replace('"%s"' % k, '"__k__"')) if False else re.search('"%s": (\\[[^\\]]*\\]|[0-9.]+)' % k, d)
        if mm:
            vals[k] = mm.group(1)
    try:
        ct = eval(vals["ctok"])
        sp = float(vals["span"])
        print("%s n=%d span=%.1f ctok=%s agg_real=%.2f sum_tg=%s ttft=%s" % (
            tag, len(ct), sp, vals["ctok"], sum(ct) / sp, vals.get("sum_tg", "-"), vals.get("ttft", "-")))
    except Exception:
        print(tag, "PARSE-ERR", list(vals.items())[:3])
