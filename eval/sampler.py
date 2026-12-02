"""Per-second lane sampler: engine counters, per-GPU bytes, and per-stage shares.

Columns are append-only: everything up to `vram` is the historical shape, the stage block
comes after it, so older readers (`pipebreak.py` and friends) keep working.

The stage block turns the 7.4 ms-per-stage arithmetic from an inference into a direct read:
`st_s` / `st_steps` is the wall each stage spent inside the engine per step it took part in,
and `st_share` is that stage's slice of the round.  A flat `st_share` across cards means the
layer split is balanced; a rising one on card 0 with idle neighbours is the "one card does
the work" signature.

usage: sampler.py URL KEY OUT SECONDS
"""
import json
import sys
import time
import urllib.request
import csv

URL, KEY, OUT, SECS = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4])


def snap():
    r = urllib.request.Request(URL)
    r.add_header("Authorization", "Bearer " + KEY)
    with urllib.request.urlopen(r, timeout=8) as f:
        return json.loads(f.read().decode())


def pg(d):
    o = {}
    for g in d["gpus"]:
        m = g.get("memory") or {}
        lk = sum((l.get("legion_rx_bytes") or 0.0) + (l.get("legion_tx_bytes") or 0.0)
                 for l in (g.get("links") or []))
        o[g["index"]] = (float(m.get("legion_bytes") or 0.0),
                         float(m.get("legion_seconds") or 0.0), lk)
    return o


def stg(d):
    o = {}
    for i, s in enumerate(d.get("engine", {}).get("stages") or []):
        o[i] = (float(s.get("seconds") or 0.0), int(s.get("steps") or 0),
                float((s.get("link") or 0.0)), int(s.get("experts_streamed") or 0),
                float(s.get("kv_host") or 0.0), s.get("device"))
    return o


def ph(d, name):
    """`engine.decode` / `engine.prefill` are model_bytes phase records: seconds and steps.

    Their deltas are the engine's own bill of how much wall went to prompt-bearing work and how
    much to decode-only work - the number that the sampled step lines cannot give back.
    """
    p = d.get("engine", {}).get(name) or {}
    return (float(p.get("seconds") or 0.0), int(p.get("steps") or 0),
            float(p.get("experts_streamed") or 0.0), float(p.get("device") or 0.0))


prev, pSt, pt = None, None, None
pDec = pPf = (0.0, 0, 0.0, 0.0)
pLp = 0.0
STAGEOUT = OUT + ".stages" if not OUT.endswith(".csv") else OUT.replace(".csv", ".stages.csv")
if not STAGEOUT.endswith(".csv"):
    STAGEOUT += ".csv"
f = open(OUT, "w", buffering=1)
fs = open(STAGEOUT, "w", buffering=1)
w = csv.writer(f)
w.writerow(["t", "wall", "run", "dec", "pref", "wait", "gpu", "dbusy", "dev_gb", "dlink_gb",
            "mem_busy", "sm_busy", "vram", "steps", "gen", "prompt",
            "dec_s", "dec_steps", "dec_exp", "pf_s", "pf_steps", "pf_exp", "loop_us"])
ws = csv.writer(fs)
ws.writerow(["t", "wall", "run", "dec", "pref", "wait", "stage", "dev",
             "st_s", "st_steps", "st_ms_step", "st_share", "st_gb", "st_exp", "st_kvh"])
while time.time() - (pt or time.time()) < SECS or pt is None:
    try:
        d = snap()
        t = time.time()
        cur = pg(d)
        cs = stg(d)
        e = d.get("engine", {})
        dec = ph(d, "decode")
        pf = ph(d, "prefill")
        lp = sum(float(x.get("us") or 0.0) for x in (e.get("step_phases") or []))
        if prev is not None and pt is not None:
            wall = t - pt
            tot = sum(cs[x][0] - pSt[x][0] for x in cs if x in pSt)
            for g in sorted(cur):
                if g not in prev:
                    continue
                dd = cur[g][0] - prev[g][0]
                ds = cur[g][1] - prev[g][1]
                dl = cur[g][2] - prev[g][2]
                gg = [x for x in d["gpus"] if x["index"] == g][0]
                w.writerow(["%.1f" % (t - pt), "%.3f" % wall,
                            e.get("running"), e.get("decoding"), e.get("prefilling"),
                            e.get("waiting"), g, "%.4f" % ds, "%.0f" % dd, "%.0f" % dl,
                            gg.get("mem_busy_pct"), gg.get("sm_busy_pct"),
                            gg.get("vram_used"),
                            e.get("steps"), e.get("generated_tokens"), e.get("prompt_tokens"),
                            "%.4f" % (dec[0] - pDec[0]), dec[1] - pDec[1], "%.0f" % (dec[2] - pDec[2]),
                            "%.4f" % (pf[0] - pPf[0]), pf[1] - pPf[1], "%.0f" % (pf[2] - pPf[2]),
                            "%.0f" % (lp - pLp)])
            for i in sorted(cs):
                if i not in pSt:
                    continue
                dsec = cs[i][0] - pSt[i][0]
                dsteps = cs[i][1] - pSt[i][1]
                ws.writerow(["%.1f" % (t - pt), "%.3f" % wall,
                            e.get("running"), e.get("decoding"), e.get("prefilling"),
                            e.get("waiting"), i, cs[i][5], "%.4f" % dsec, dsteps,
                            "%.2f" % (1000.0 * dsec / dsteps if dsteps else 0.0),
                            "%.3f" % (dsec / tot if tot else 0.0),
                            "%.0f" % (cs[i][2] - pSt[i][2]),
                            cs[i][3] - pSt[i][3], "%.4f" % (cs[i][4] - pSt[i][4])])
        prev, pSt, pt = cur, cs, t
        pDec, pPf, pLp = dec, pf, lp
    except Exception as ex:
        sys.stderr.write("err %s\n" % ex)
    time.sleep(1.0)
f.close()
fs.close()
