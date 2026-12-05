import hashlib, json, os, urllib.request
URL = "http://127.0.0.1:" + os.environ.get("DETPORT", "8090")
KEY = os.environ["LB_API_KEY"]

def served():
    """The lane's model id, read rather than assumed - production renamed itself once already."""
    if os.environ.get("DETMODEL"):
        return os.environ["DETMODEL"]
    req = urllib.request.Request(URL + "/v1/models", headers={"x-api-key": KEY})
    with urllib.request.urlopen(req, timeout=60) as x:
        return json.loads(x.read().decode())["data"][0]["id"]

MODEL = served()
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
        headers={"Content-Type": "application/json", "x-api-key": KEY})
    with urllib.request.urlopen(req, timeout=600) as x:
        d = json.loads(x.read().decode())
    return (d["choices"][0]["message"].get("content") or "")
for run in range(3):
    shas = [hashlib.sha256(ask(q).encode()).hexdigest()[:16] for q in QS]
    print("run", run, " ".join(shas))
