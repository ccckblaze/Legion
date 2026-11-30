"""Interference gauge: what a cold deep prompt does to streams that are ALREADY decoding.

Pure-decode fixtures cannot see the cost of a lend: in aggarm/fullwindow the prefill and the decode
never overlap, so `expert cache lent` (93% of wall time during a real cold storm, see runbook S435)
is invisible. This one holds four streams decoding steadily and drops ONE cold 262K prompt into the
middle of it, then reports the shape of the damage per 10 s bin:

  baseline_tg  steady rate before the intrusion
  valley_tg    worst bin after it          <- what a user actually feels
  recovery_s   bins until back to 90% of baseline
  intruder     its own TTFT and prefill rate (the price paid on the other side)

`--prefill-keep-cache` trades exactly these against each other, so this is its only honest gauge.

usage: interf.py LABEL [n=4] [win=123000] [gen=1200] [intrude_at=25] [itokens=262144]
Prints numbers only - never model text.
"""
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

URL = os.environ.get("LB_URL", "http://127.0.0.1:8090")
KEY = os.environ.get("LB_API_KEY", "")
MODEL = os.environ.get("AB_MODEL", "qwen3.8-flash-next-test")
OUT = os.environ.get("INTERF_OUT", "/data/work/legion/interf.jsonl")
BIN = float(os.environ.get("INTERF_BIN", "10"))
CT = 3.6          # chars per token, the same constant aggarm calibrates with

label = sys.argv[1]
# argument discipline (runbook S434.10): clamp every caller-supplied number
n = max(1, min(6, int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 4))
win = max(1024, min(262144, int(sys.argv[3]) if len(sys.argv) > 3 else 123000))
gen = max(64, min(4096, int(sys.argv[4]) if len(sys.argv) > 4 else 1200))
intrude_at = max(1.0, min(300.0, float(sys.argv[5]) if len(sys.argv) > 5 else 25.0))
itokens = max(4096, min(262144, int(sys.argv[6]) if len(sys.argv) > 6 else 262144))
IGEN = 256
MARGIN = 1536     # tokens of slack: the char estimate is not exact and a 400 would silently void a run
SALT = os.environ.get("INTERF_SALT", str(int(time.time())))
TAG = abs(hash(label + SALT)) % 100000


def payload(i, tokens):
    seed = 7000 + i * 91 + TAG
    unit = ("Steady session %d marker %d: multi-agent benchmark on a POWER9 box with four "
            "Tesla V100 cards. " % (i, seed))
    want = int(tokens * CT)
    parts, have, k = [], 0, 0
    while have < want:
        k += 1
        parts.append(unit + "Line %d carries calibration sample %d of node %d at drift %0.3f ppm. "
                     % (k, (k * 37 + seed) % 9973, k % 4, (k * 0.0131 + seed) % 9.87))
        have = sum(len(x) for x in parts)
    return "".join(parts)[:want] + " Question %d: count down from 90000 in digits." % seed


def stream(text, mt, res, name, t_origin=None):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": mt, "ignore_eos": True, "stream": True}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    rec = {"t0": time.time(), "ttft": None, "finish": None, "err": None, "arrivals": [], "http": None}
    res[name] = rec
    try:
        with urllib.request.urlopen(req, timeout=3600) as x:
            for raw in x:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                seg = line[5:].strip()
                if seg == "[DONE]":
                    break
                try:
                    d = json.loads(seg)
                except Exception:
                    continue
                ch = (d.get("choices") or [{}])[0]
                if ch.get("finish_reason"):
                    rec["finish"] = ch["finish_reason"]
                for key in ("content", "reasoning_content"):
                    piece = (ch.get("delta") or {}).get(key)
                    if piece:
                        now = time.time()
                        if rec["ttft"] is None:
                            rec["ttft"] = now - rec["t0"]
                        rec["arrivals"].append((now, len(piece)))
    except urllib.error.HTTPError as e:
        rec["http"] = e.code
        rec["err"] = "http-%d" % e.code
    except Exception as e:
        rec["err"] = type(e).__name__
    rec["span"] = time.time() - rec["t0"]


def bins(rec, origin):
    """tokens delivered per BIN-second bucket, as a rate"""
    if not rec or rec.get("err"):
        return []
    out = {}
    for t, ln in rec["arrivals"]:
        b = int((t - origin) / BIN)
        out[b] = out.get(b, 0.0) + ln / CT
    return [round(out.get(b, 0.0) / BIN, 2) for b in range(0, max(out) + 1)] if out else []


def main():
    res = {}
    print("arm %s: n=%d win=%d gen=%d intrude_at=%.0fs itokens=%d" % (
        label, n, win, gen, intrude_at, itokens), flush=True)
    for i in range(n):                       # warm: sequential cold prefills, none of them during measurement
        one = {}
        stream(payload(i, win), 1, one, "w%d" % i)
        r = one["w%d" % i]
        print("   warm %d: %s%s" % (i, r["err"] or "ok", " ttft=%.1f" % r["ttft"] if r["ttft"] else ""),
              flush=True)
    one = {}
    iprompt = payload(99, itokens - MARGIN)
    stream(iprompt, 1, one, "wi")            # warm the intruder separately, then re-salt for the cold run
    print("   warm intruder: %s" % (one["wi"]["err"] or "ok"), flush=True)

    th = []
    origin = time.time()
    for i in range(n):
        th.append(threading.Thread(target=stream, args=(payload(i, win), gen, res, "s%d" % i), daemon=True))
    for t in th:
        t.start()
    time.sleep(intrude_at)
    cold = payload(98, itokens - MARGIN)      # different seed -> genuinely cold, this is the intrusion
    ti = threading.Thread(target=stream, args=(cold, IGEN, res, "intruder"))
    ti.start()
    for t in th:
        t.join()
    ti.join()

    per = []
    series = []
    for i in range(n):
        rec = res.get("s%d" % i)
        if not rec or rec.get("err"):
            per.append(None)
            series.append([])
            continue
        b = bins(rec, origin)
        series.append(b)
        toks = sum(x * BIN for x in b)
        dur = rec["span"] - (rec["ttft"] or 0)
        per.append(round(toks / dur, 2) if dur > 0 else None)
    intr = res.get("intruder") or {}
    ptoks = sum(len(x) for _, x in intr.get("arrivals", [])) / CT
    base = [s for s in series if s]
    pre = [v for row in base for v in row[:int(intrude_at / BIN)]]
    post = [min(row[int(intrude_at / BIN):]) if len(row) > int(intrude_at / BIN) else None
            for row in base]
    post = [p for p in post if p]
    print(json.dumps({
        "label": label, "n": n, "win": win, "gen": gen, "itokens": itokens,
        "steady_tg": per,
        "steady_agg": round(sum(x for x in per if x), 2) if any(per) else None,
        "steady_ttft": [round(res["s%d" % i]["ttft"], 2) if res.get("s%d" % i, {}).get("ttft") else None
                        for i in range(n)],
        "baseline_bin_tg": round(sum(pre) / len(base), 2) if pre and base else None,
        "valley_bin_tg": round(min(post), 2) if post else None,
        "per_stream_bins": series,
        "intruder": {"err": intr.get("err"), "http": intr.get("http"),
                     "ttft": round(intr["ttft"], 2) if intr.get("ttft") else None,
                     "span": round(intr.get("span", 0), 2),
                     "ctok": round(ptoks, 1)},
    }, sort_keys=True), flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps({"label": label, "arm": os.environ.get("INTERF_ARM_NOTE", ""),
                            "steady_agg": sum(x for x in per if x) if any(per) else None,
                            "baseline": round(sum(pre) / len(base), 2) if pre and base else None,
                            "valley": round(min(post), 2) if post else None,
                            "intruder": intr.get("err") or "ok", "ts": time.time()}) + "\n")


main()
