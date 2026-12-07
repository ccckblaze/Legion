# pipeprobe - does the pipelined (groups-in-flight) path hand a looped core's
# stage-to-stage channels (anchor, s_prev) correctly?
#
# One boot, C4 of four distinct short prompts, greedy, digests per stream.
# Run it twice on the SAME binary: LEGION_PIPE_MIN_GROUP=1 (k=4>=2: pipelined
# rounds) and =4 (groups_of(4,4,4)=1<2: whole steps). Equal digests prove the
# pipelined path computes what the whole-step path computes; unequal ones on a
# looped core point at a missing hand-off copy (the residual rides it too, so
# a wholly wrong window would not be deterministic at all).
import hashlib, json, os, sys, urllib.request, concurrent.futures

URL = "http://127.0.0.1:" + os.environ.get("PIPE_PORT", "8097")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("PIPE_MODEL", "qwen3.8-flash-next-test")
GEN = int(os.environ.get("PIPE_GEN", "192"))
QS = [
 "List four reasons lakes freeze from the top down, numbered. Under 90 words.",
 "Write a haiku about a GPU fan failing at 3am, then one sentence on what it says about thermal design.",
 "A contract signed 1873 by Elias Thorn renewed every 9 years. Give the year of its third renewal with one line of arithmetic.",
 "Summarise in three bullets why NUMA balance matters when expert weights stream over C2C.",
]
def ask(q):
    body = {"model": MODEL, "messages": [{"role": "user", "content": q}],
            "max_tokens": GEN, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-api-key": KEY})
    with urllib.request.urlopen(req, timeout=900) as x:
        d = json.loads(x.read().decode())
    m = d["choices"][0]["message"]
    # A thinking model answers through `reasoning_content` (q4loop's smoke lesson): reading
    # only `content` hashes the empty string for every stream.
    return (m.get("content") or "") + (m.get("reasoning_content") or m.get("reasoning") or "")
tag = sys.argv[1] if len(sys.argv) > 1 else "c4"
with concurrent.futures.ThreadPoolExecutor(max_workers=len(QS)) as pool:
    outs = list(pool.map(ask, QS))
for i, o in enumerate(outs):
    print(f"{tag} {i} {hashlib.sha256(o.encode()).hexdigest()[:16]} {len(o.split())}w")
print(f"{tag} all " + " ".join(hashlib.sha256(o.encode()).hexdigest()[:16] for o in outs))
