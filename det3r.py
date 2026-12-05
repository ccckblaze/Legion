"""det3r - determinism for models that answer in the reasoning channel.

det3.py hashes message.content only, which is empty for a thinking model, so every prompt
hashes to the empty string and the gate says nothing. This hashes content + reasoning, and
reports the first answer so an operator can see the channel is real.

env: LB_URL (default http://127.0.0.1:8097), LB_API_KEY, LB_MODEL
"""
import hashlib, json, os, urllib.request
URL = os.environ.get("LB_URL", "http://127.0.0.1:8097").rstrip("/")
KEY = os.environ["LB_API_KEY"]
MODEL = os.environ.get("LB_MODEL", "qwen3.8-flash-next-test")
QS = [
 "What is 27 times 43? Reply with just the number.",
 "A train covers 96 km in 48 minutes. What is its speed in km/h? Reply with just the number.",
 "The Arkwright contract was signed in 1873 by Elias Thorn. In what year was the contract signed? Reply with just the year.",
 "How many whole hours are in 500 minutes? Reply with just the number.",
 "Explain quickly: why do pipes sometimes sing when water runs? Two short sentences.",
 "Reply with exactly: LOCUS-9",
]
def ask(pt):
    body = {"model": MODEL, "messages": [{"role": "user", "content": pt}],
            "max_tokens": 512, "temperature": 0}
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-api-key": KEY,
                 "Authorization": "Bearer " + KEY})
    with urllib.request.urlopen(req, timeout=600) as x:
        m = json.loads(x.read())["choices"][0]["message"]
    return (m.get("content") or "") + chr(1) + (m.get("reasoning") or m.get("reasoning_content") or "")
same = True
prev = None
for run in range(3):
    outs = [ask(q) for q in QS]
    shas = [hashlib.sha256(o.encode()).hexdigest()[:16] for o in outs]
    print("run", run, " ".join(shas), flush=True)
    if prev is not None and shas != prev:
        same = False
        print("NONDETERMINISTIC at run", run, flush=True)
    prev = shas
print("answer0:", repr(outs[0][:160]), flush=True)
print("DETERMINISM-PASS" if same else "DETERMINISM-FAIL", flush=True)
