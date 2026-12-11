#!/usr/bin/env python3
"""s93sum.py - the storm-collar readout (docs 59.23 queue).

Consumes the f6/s93-b<boot>-<arm>-s<storm>.json files written by s93chain.sh and prints,
per arm: the storm walls and aggregates (median over storms within a boot, first storm of
the first boot dropped by the caller), the warm-probe floor while the storm runs (the
collateral number - the lowest probe tg seen mid-storm), and the recovery time from the
last storm stream returning to the first probe round back at >=90% of the quiet baseline.

usage: s93sum.py [glob]
"""
import glob
import json
import os
import statistics as st
import sys


def probe_tg(entry):
    return [p["tg"] for p in entry["probes"] if p.get("tg")]


def main():
    pat = sys.argv[1] if len(sys.argv) > 1 else "f6/s93-b*-*.json"
    rows = {}
    for path in sorted(glob.glob(pat)):
        name = os.path.basename(path).removesuffix(".json")
        try:
            d = json.load(open(path))
        except Exception:
            print(f"SKIP  {name}: unreadable (empty json = crashed fixture)")
            continue
        parts = name.split("-")  # s93 - b<boot> - <arm> - s<storm>
        boot, arm, storm = parts[1][1:], parts[2], parts[3]
        # baseline is a flat list of probe dicts (the fixture's last round), the other
        # phases are rounds with a "probes" list.
        qbase = [p["tg"] for p in d["baseline"] if p.get("tg")]
        base = max(st.median(qbase) if qbase else 1.0, 0.01)
        dur = [min(probe_tg(e)) for e in d["during"] if probe_tg(e)]
        after = [(e["t"] - d["storm"]["wall"], max(probe_tg(e))) for e in d["after"] if probe_tg(e)]
        rec = next((t for t, tg in after if tg >= 0.9 * base), None)
        rows.setdefault((int(boot), arm), []).append({
            "storm": storm,
            "wall": d["storm"]["wall"],
            "agg": d["storm"]["agg"],
            "tgmed": st.median(d["storm"]["tg_all"]) if d["storm"]["tg_all"] else 0.0,
            "errs": d["storm"]["errs"],
            "floor": min(dur) if dur else None,
            "rec": rec,
            "base": base,
        })
    if not rows:
        print("no readable s93 json under", pat)
        return 1
    print(f"{'boot':>4} {'arm':<8} {'storm':<3} {'wall_s':>7} {'agg_t/s':>8} {'storm_tg':>8} "
          f"{'errs':>4} {'probe_floor':>11} {'recover_s':>9} {'quiet_base':>10}")
    for (boot, arm), rs in sorted(rows.items()):
        for r in rs:
            floor = f"{r['floor']:.1f}" if r["floor"] is not None else "-"
            rec = f"{r['rec']:.0f}" if r["rec"] is not None else ">tail"
            print(f"{boot:>4} {arm:<8} {r['storm']:<3} {r['wall']:>7.0f} {r['agg']:>8.1f} "
                  f"{r['tgmed']:>8.1f} {r['errs']:>4} {floor:>11} {rec:>9} {r['base']:>10.1f}")
    # per-arm medians across everything gathered
    print("-" * 78)
    per = {}
    for (_, arm), rs in rows.items():
        per.setdefault(arm, []).extend(rs)
    for arm, rs in sorted(per.items()):
        walls = [r["wall"] for r in rs]
        floors = [r["floor"] for r in rs if r["floor"] is not None]
        recs = [r["rec"] for r in rs if r["rec"] is not None]
        print(f"{arm:<10} n={len(rs)} wall_med={st.median(walls):.0f}s "
              f"agg_med={st.median([r['agg'] for r in rs]):.1f} "
              f"floor_med={st.median(floors) if floors else float('nan'):.1f} "
              f"rec_med={st.median(recs) if recs else float('nan'):.0f}s")


if __name__ == "__main__":
    sys.exit(main())
