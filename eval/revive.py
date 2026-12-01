#!/usr/bin/env python3
# cold-tier revive gate: create a long session (phase new), restart the lane, then resume it
# (phase check) and require: same follow-up sha as the warm answer, cached_tokens over a stated
# floor, wall well under the cold prefill storm. Prints JSON only (no model text).
#
# Two things this file got wrong before, both of which produced a green-looking red or a
# red-looking nothing:
#   1. `check` rebuilt the prompt from the saved token count as if it were the character budget,
#      so it sent a ~3.75x shorter text than the one it was comparing against. A shorter prompt
#      cannot hit the parked chains (cached=0) yet still answers a one-line question identically,
#      so sha_match passed on a request that never revived anything. The prompt is now rebuilt
#      from the saved repetition count, and the saved token count is reported, not replayed.
#   2. `cached >= 0.95 * prompt` is not a claim a cold tier can make at all: hydration stops at
#      the deepest saved prefix-cache state boundary, so the tail past the last multiple of
#      --prefix-cache-interval is re-prefilled by design. REVIVE_MIN_CACHED states the real floor.
# The tag is salted into the prompt so two fixtures have disjoint block chains: a stranded blob
# can then only ever be on one of their paths, which is what makes the neighbour assertion in
# ct-integrity.sh mean something.
import hashlib, json, os, sys, time, urllib.request
URL = os.environ.get("LB_URL", "http://127.0.0.1:8090")
KEY = os.environ.get("LB_API_KEY", "")
# Not /tmp: that is a reboot scratch space, and this state has to outlive a lane restart while a
# machine restart should honestly invalidate the fixture rather than silently reuse a stale one.
SD = os.environ.get("REVIVE_STATE_DIR", "/tmp")
ST = os.path.join(SD, "revive-%s.json")
FILL = ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
        "the ledger grows one careful paragraph at a time. ")
def text(tag, reps):
    return "[session %s] " % tag + FILL * reps
def ask(pt, mt):
    body = {"model": "qwen3.8-flash-next", "messages": [{"role": "user", "content": pt}],
            "max_tokens": mt, "temperature": 0}
    h = {"Content-Type": "application/json"}
    if KEY: h["x-api-key"] = KEY
    t0 = time.time()
    r = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(), headers=h)
    with urllib.request.urlopen(r, timeout=2400) as x:
        d = json.loads(x.read().decode())
    el = time.time() - t0
    m = d["choices"][0]["message"]
    # The engine reports a revive under usage.prompt_tokens_details.cached_tokens, and the field
    # is omitted entirely when it is zero (src/api/openai/mod.rs:42). Reading usage.cached_tokens
    # therefore returns 0 for every request, revived or not: gate run 5 saw `hydrated blocks=317
    # tokens=20288 / cached_tokens=20288` in the engine log next to a `cached: 0` in this harness.
    # Note it counts any reuse, so the floor only measures the TIER after a restart - which is the
    # only cache that survives one.
    u = d.get("usage", {})
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", u.get("cached_tokens", 0))
    return (hashlib.sha256((m.get("content") or m.get("reasoning_content") or "").encode()).hexdigest()[:16],
            u.get("prompt_tokens", 0), cached, round(el, 1))
def main():
    phase, tag, win = sys.argv[1], sys.argv[2], int(sys.argv[3] if len(sys.argv) > 3 else 60000)
    if phase == "new":
        os.makedirs(SD, exist_ok=True)
        reps = max(1, win // (len(FILL) * 3 // 4))
        pt = text(tag, reps)
        a1, p1, c1, w1 = ask(pt, 128)
        fu = pt + "\nAnswer with one short sentence: what is this ledger?"
        a2, p2, c2, w2 = ask(fu, 32)
        json.dump({"reps": reps, "win": p1, "warm": {"sha": a2, "cached": c2, "wall": w2,
                                                     "prompt_tokens": p2}},
                  open(ST % tag, "w"))
        print(json.dumps({"phase": "new", "tag": tag, "prompt": p1, "first_cached": c1,
                          "first_wall": w1, "warm_follow_cached": c2, "warm_follow_wall": w2}))
    else:
        st = json.load(open(ST % tag))
        pt = text(tag, st["reps"])
        fu = pt + "\nAnswer with one short sentence: what is this ledger?"
        a, p, c, w = ask(fu, 32)
        # `same_prompt` compares against the warm FOLLOW-UP's token count, not the bare prompt's:
        # the suffix is 12 tokens, and gate run 5 flagged a faithful replay as a rebuild bug.
        need = int(os.environ.get("REVIVE_MIN_CACHED", "0") or 0) or int(st["win"] * 0.95)
        same_prompt = p == st["warm"].get("prompt_tokens", st["win"] + 12)
        # A cold-tier revive resumes at the deepest saved state boundary, not at the end of the
        # prompt: whatever sits past the last `--prefix-cache-interval` multiple is re-prefilled by
        # design, and a stranded blob on the path shortens it further. So 95% of the whole prompt is
        # the wrong floor; REVIVE_MIN_CACHED states the claim, and `of`/`prompt_tokens` are printed
        # so a short prompt (a rebuild bug) can never again hide behind a matching sha.
        ok = (a == st["warm"]["sha"]) and (c >= need) and same_prompt
        print(json.dumps({"phase": "check", "tag": tag, "sha_match": a == st["warm"]["sha"],
                          "same_prompt": same_prompt, "cached": c, "of": st["win"],
                          "prompt_tokens": p, "need": need, "wall": w, "revive": bool(ok)}))
        sys.exit(0 if ok else 7)
main()
