#!/usr/bin/env python3.11
# needlereplay.py - the S85Q final-fit prompt (ptok 261377) returns completion_tokens=0 on both the
# cold run and the warm replay, for frac 0.25 and 0.5 alike, while the same frac's earlier fit
# iterations (259425, 261612) answered. All four shapes are deep-window; only the text differs.
# This re-derives the exact fitted text (deterministic; every fit iteration is already cached in
# this boot, so the reconstruction is seconds, not another 6-minute prefill) and asks variants:
#   plain        - reproduce the empty answer
#   ignore_eos   - is the answer there once EOS is refused? (model knows vs model broke)
#   temp .7      - does sampling escape the EOS?
#   tail+1unit   - one filler unit inserted before the question: does a ~65-token shift move the cliff?
# Writes digests/short excerpts only. Run on the s85q boot (8099) AFTER s85r finishes.
#
# env: AGG_URL, LB_API_KEY, AGG_MODEL, RP_FRACS=0.25,0.5, RP_OUT, DTOK=512, AGG_SEED, AGG_HEADROOM
import json, os, sys, time, urllib.error, urllib.request

SRC = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "needledeep2.py")).read()
CUT = SRC.index("\nprobe = build(")
ns = {"__name__": "needledeep2_lib"}
exec(compile(SRC[:CUT], "needledeep2.py", "exec"), ns)
build, units_of, TARGET, DTOK = ns["build"], ns["units_of"], ns["TARGET"], ns["DTOK"]
BASE = os.environ.get("AGG_URL", "http://127.0.0.1:8099")
KEY = os.environ.get("LB_API_KEY", "")
ns["BASE"] = BASE
ns["KEY"] = KEY
MODEL = os.environ.get("AGG_MODEL", "qwen3.8-flash-next-test")
FRACS = [float(x) for x in os.environ.get("RP_FRACS", "0.25,0.5").split(",")]
CODES = {}
for line in open("/data/work/legion/f6/q-needle-cold.jsonl", errors="ignore"):
    d = json.loads(line)
    CODES[d["frac"]] = d["code"]
OUT = os.environ.get("RP_OUT", "/data/work/legion/f6/needlereplay.jsonl")


def ask(text, tag, ignore_eos=False, temperature=0.0):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": DTOK, "temperature": temperature}
    if ignore_eos:
        body["ignore_eos"] = True
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer " + KEY})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=9000) as f:
            d = json.load(f)
    except Exception as e:
        r = {"err": repr(e)[:160]}
        print("  %-12s ERR %s" % (tag, r["err"]), flush=True)
        return r, "", ""
    ch = d["choices"][0]
    m = ch["message"]
    content = m.get("content") or ""
    reason = m.get("reasoning_content") or ""
    u = d.get("usage", {})
    r = {"tag": tag, "frac": None, "ptok": u.get("prompt_tokens"), "ctok": u.get("completion_tokens"),
         "cached": u.get("cached_tokens"), "finish": ch.get("finish_reason"),
         "wall": round(time.time() - t0, 2), "excerpt": (content or reason)[:80]}
    return r, content, reason


for frac in FRACS:
    code = CODES[frac]
    tcache = "/data/work/legion/f6/rp-fit-%s.txt" % frac
    if os.path.exists(tcache):
        # the fitted text is deterministic per (frac, code); reuse it across boots so an arm
        # restart does not pay the fit() calibration (up to three deep generations) again.
        text = open(tcache).read()
        ptok = None
    else:
        # re-derive ratio the same way needledeep2 did (its 4046-token probe is cached in this boot)
        ptok_probe, why = ns["measure"](build(0.5, 12000, 123456789)[0])
        if ptok_probe is None:
            raise SystemExit("ratio probe refused: %s" % why)
        ratio = len(build(0.5, 12000, 123456789)[0]) / float(ptok_probe)
        text, ptok, _at, _k = ns["fit"](frac, ratio, code)
        open(tcache, "w").write(text)
    print("frac=%.2f code=%d refit ptok=%s (jsonl says %d) cached=%s" % (frac, code, ptok, 261377, ptok is None), flush=True)
    unit = ns["unit"](0, ns["SEED"])
    tailtext = text[: text.rindex(" Question:")] + unit + text[text.rindex(" Question:"):]
    for tag, kwargs, txt in [("plain", {}, text), ("ignore_eos", {"ignore_eos": True}, text),
                              ("temp07", {"temperature": 0.7}, text), ("tail1u", {}, tailtext)]:
        res, content, reason = ask(txt, tag, **kwargs)
        res["frac"] = frac
        res["hit"] = str(code) in (content + reason)
        with open(OUT, "a") as fh:
            fh.write(json.dumps(res, ensure_ascii=False) + "\n")
        print("  %-12s ptok=%s ctok=%s finish=%s hit=%s wall=%.2fs %s"
              % (tag, res.get("ptok"), res.get("ctok"), res.get("finish"), res["hit"],
                 res.get("wall", 0), res.get("excerpt", res.get("err", ""))[:60]), flush=True)
print("REPLAY-DONE", flush=True)
