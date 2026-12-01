#!/usr/bin/env python3
# Cold-tier revive harness: N distinct full-window sessions, cold compute -> restart -> revive from disk.
# Prints integers, labels and hashes only - never model text.
#
# One file for both lanes: the prod and dev copies differed only in their tier directory, their
# state files and which log prefix they read, so a fix landed twice or (more often) once. Set
# REV_TAG / REV_LOG_GLOB / REV_TIER per lane instead.
import hashlib, json, os, re, sys, threading, time, urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8090")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
TARGET = int(os.environ.get("REV_TARGET", "262144"))
GEN = int(os.environ.get("REV_GEN", "256"))
REPS = int(os.environ.get("REV_REPS", "10910"))
NS = int(os.environ.get("REV_N", "4"))
BASE = int(os.environ.get("REV_BASE", "20"))
PREFIX_INTERVAL = int(os.environ.get("REV_PREFIX_INTERVAL", "8192"))
TIER = os.environ.get("REV_TIER", "/data/cache/conv-tier-prod")
LOGD = "/data/work/legion/logs"
SFX = (os.environ.get("REV_TAG") or "").strip("-")
SFX = "-" + SFX if SFX else ""
LOGGLOB = os.environ.get("REV_LOG_GLOB", "legion-4-")
STATE = LOGD + "/ct-revive%s-state.json" % SFX
FILL = ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
        "the ledger grows one careful paragraph at a time. ")
FINE = "7 "
TAIL = FILL * REPS
TAILH = hashlib.sha256(TAIL.encode()).hexdigest()[:12]
LETTERS = list("abcdefghijklmnopqrstuvwxyz")
OUT = open(LOGD + "/ct-revive%s.jsonl" % SFX, "a")


def hdrs():
    h = {"Content-Type": "application/json"}
    if KEY:
        h["Authorization"] = "Bearer " + KEY
    return h


def body(i):
    return LETTERS[(BASE + i) % 26] + TAIL


def post(text_, gen, tmo=4200):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": text_}],
               "max_tokens": gen, "temperature": 0, "stream": False}
    t0 = time.time()
    try:
        req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                     headers=hdrs())
        with urllib.request.urlopen(req, timeout=tmo) as x:
            d = json.loads(x.read().decode())
        ch = d["choices"][0]
        m = ch.get("message") or {}
        c = json.dumps(m, sort_keys=True, ensure_ascii=False) + "|" + str(ch.get("finish_reason"))
        tm = d.get("timings") or {}
        u = d.get("usage") or {}
        return {"ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"),
                "span": round(time.time() - t0, 1), "sha": hashlib.sha256(c.encode()).hexdigest()[:16],
                "clen": len(c), "finish": ch.get("finish_reason"), "tg": tm.get("predicted_per_second"),
                "pp": tm.get("prompt_per_second"), "err": None}
    except Exception as e:
        return {"ptok": None, "ctok": None, "span": round(time.time() - t0, 1), "sha": None,
                "clen": 0, "finish": None, "tg": None, "pp": None, "err": type(e).__name__ + ":" + str(e)[:60]}


def emit(rec):
    OUT.write(json.dumps(rec) + "\n")
    OUT.flush()
    print(json.dumps(rec), flush=True)


def tier_stats():
    nb = sb = nst = sst = 0
    for sub in ("blocks", "states"):
        root = os.path.join(TIER, sub)
        for _d, _f, files in os.walk(root):
            for fn in files:
                try:
                    sz = os.stat(os.path.join(_d, fn)).st_size
                except OSError:
                    continue
                if sub == "blocks":
                    nb += 1; sb += sz
                else:
                    nst += 1; sst += sz
    pend = len(os.listdir(os.path.join(TIER, "pending"))) if os.path.isdir(os.path.join(TIER, "pending")) else -1
    return {"tier_blocks": nb, "tier_block_gib": round(sb / 2**30, 2), "tier_states": nst,
            "tier_state_gib": round(sst / 2**30, 2), "pending_files": pend}


def cur_log():
    fs = sorted([f for f in os.listdir(LOGD) if f.startswith(LOGGLOB) and f.endswith(".log")])
    return os.path.join(LOGD, fs[-1]) if fs else None


def hydrated_lines(path, off):
    out = []
    if not path or not os.path.exists(path):
        return out, 0
    with open(path, "rb") as f:
        f.seek(off)
        txt = f.read().decode(errors="replace")
    for m in re.finditer(r"conv tier: hydrated blocks=(\d+) tokens=(\d+)", txt):
        out.append((int(m.group(1)), int(m.group(2))))
    return out, os.path.getsize(path)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "cold"
    mk = {"kind": "mark", "mode": mode, "target": TARGET, "gen": GEN, "reps": REPS, "tailh": TAILH,
          "ns": NS, "base": BASE, "log": cur_log(),
          "log_off": os.path.getsize(cur_log()) if cur_log() else 0}
    mk.update(tier_stats())
    emit(mk)
    if mode == "cold":
        res = []
        for i in range(NS):
            r = post(body(i), GEN)
            rec = dict([("kind", "cold"), ("i", i), ("exact", (r["ptok"] or 0) + (r["ctok"] or 0) == TARGET)] + list(r.items()))
            emit(rec)
            res.append(r)
        json.dump({"tailh": TAILH, "target": TARGET, "gen": GEN, "shas": [x["sha"] for x in res],
                   "ptoks": [x["ptok"] for x in res], "spans": [x["span"] for x in res],
                   "mark_log": mk["log"], "mark_off": mk["log_off"]}, open(STATE, "w"))
        emit(dict([("kind", "cold-done")] + list(tier_stats().items())))
    elif mode == "settle":
        last = None
        stable = 0
        for _ in range(40):
            s = tier_stats()
            if last and s["tier_blocks"] == last["tier_blocks"] and s["pending_files"] == 0:
                stable += 1
                if stable >= 3:
                    emit(dict([("kind", "settled"), ("stable_samples", stable)] + list(s.items())))
                    return
            else:
                stable = 0
            last = s
            time.sleep(10)
        emit(dict([("kind", "settle-timeout")] + list((last or {}).items())))
    elif mode == "revive":
        prev = json.load(open(STATE))
        if prev.get("tailh") != TAILH or prev.get("target") != TARGET or prev.get("gen") != GEN:
            emit({"kind": "state-mismatch", "state_tailh": prev.get("tailh"), "run_tailh": TAILH,
                  "state_gen": prev.get("gen"), "run_gen": GEN, "reps": REPS, "base": BASE})
            return
        # Hydrations belong to the boot that served them. The old line compared a `boot_log` key
        # nothing ever wrote, so `off` was 0 either way and the boot's own warm-up restores (64-192
        # tokens each) were counted as revives. Keep the park-time file/offset when the log has not
        # rotated, and from the top of the new file when it has - then separate the warm-up-sized
        # events from the real ones by the prefix-cache interval, which no warm-up request exceeds.
        path = cur_log()
        off = 0
        if prev.get("mark_log") and path and os.path.basename(prev["mark_log"]) == os.path.basename(path):
            off = int(prev.get("mark_off") or 0)
        res = [None] * NS
        lock = threading.Lock()
        q = list(range(NS))

        def worker():
            while True:
                with lock:
                    if not q:
                        return
                    i = q.pop()
                res[i] = post(body(i), GEN)
        t0 = time.time()
        th = [threading.Thread(target=worker) for _ in range(NS)]
        for t in th:
            t.start()
        for t in th:
            t.join()
        wall = round(time.time() - t0, 1)
        for i, r in enumerate(res):
            same = prev["shas"][i] == r["sha"]
            emit(dict([("kind", "revive"), ("i", i), ("sha_match", same),
                       ("exact", (r["ptok"] or 0) + (r["ctok"] or 0) == TARGET),
                       ("cold_span", prev["spans"][i]),
                       ("speedup", round(prev["spans"][i] / r["span"], 2) if r["span"] else None)] + list(r.items())))
        hyd, _ = hydrated_lines(path, off)
        big = sorted([t for _b, t in hyd if t >= PREFIX_INTERVAL], reverse=True)
        toks = big[:NS]
        ok = [r for r in res if r and not r["err"]]
        emit({"kind": "verdict", "n": len(ok), "wall": wall,
              "agg_tok_s": round(sum(r["ctok"] or 0 for r in ok) / wall, 1) if ok and wall else None,
              "sha_all_match": all(prev["shas"][i] == res[i]["sha"] for i in range(NS)),
              "revive_med_span": sorted(r["span"] for r in ok)[len(ok) // 2] if ok else None,
              "cold_med_span": sorted(prev["spans"])[len(prev["spans"]) // 2],
              "hydrated_events": len(hyd), "hydrated_revives": len(big), "hydrated_top_tokens": toks,
              "errs": NS - len(ok)})
    elif mode in ("seq", "par"):
        refs = {}
        if os.path.exists(STATE):
            refs["cold"] = json.load(open(STATE)).get("shas")
        for k in ("revive", "seq", "par"):
            st = LOGD + "/ct-revive-%s-shas.json" % k
            if os.path.exists(st):
                refs[k] = json.load(open(st)).get("shas")
        res = [None] * NS
        t0 = time.time()
        if mode == "seq":
            for i in range(NS):
                res[i] = post(body(i), GEN)
        else:
            lock = threading.Lock()
            q = list(range(NS))

            def worker():
                while True:
                    with lock:
                        if not q:
                            return
                        i = q.pop()
                    res[i] = post(body(i), GEN)
            th = [threading.Thread(target=worker) for _ in range(NS)]
            for t in th:
                t.start()
            for t in th:
                t.join()
        wall = round(time.time() - t0, 1)
        for i, r in enumerate(res):
            emit(dict([("kind", mode), ("i", i), ("exact", (r["ptok"] or 0) + (r["ctok"] or 0) == TARGET)] + list(r.items())))
        shas = [r["sha"] for r in res]
        json.dump({"shas": shas, "spans": [r["span"] for r in res]}, open(LOGD + "/ct-revive-%s-shas.json" % mode, "w"))
        emit({"kind": "cmp-" + mode, "wall": wall,
              "vs": {k: [a == b for a, b in zip(shas, v)] for k, v in refs.items() if v},
              "spans": [r["span"] for r in res], "shas": shas,
              "errs": sum(1 for r in res if r["err"])})
    else:
        print("mode must be cold|settle|revive|seq|par")


if __name__ == "__main__":
    main()
