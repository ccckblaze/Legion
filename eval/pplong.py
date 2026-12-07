"""A single long cold prefill probe: post one ~N-token prompt, print what the client saw.

Why not fullwindow.py: its exact() calibration posts the prompt several times to land on a
byte-exact count, which at 1M tokens costs more hours than one night. The PP question is a rate,
and a rate needs a length and a duration, not an edge. The length comes back in `usage`, and the
engine's own `request done` line carries `prefill_seconds`, so the pair (prompt_tokens,
prefill_seconds) is the cold PP figure; this prints the client side so a reader can tell a refused
request from a slow one. Prints integers and labels only - never model text.

env: AB_URL (default :8095)  LB_API_KEY  PROBE_CHARS (filler length, ~3 chars/token)
     PROBE_GEN (default 128)  AB_TIMEOUT (default 12600)
"""
import json, os, sys, time, urllib.error, urllib.request

URL = os.environ.get("AB_URL", "http://127.0.0.1:8095")
KEY = os.environ.get("LB_API_KEY") or os.environ.get("STRATA_API_KEY", "")
CHARS = int(os.environ.get("PROBE_CHARS", "2700000"))
GEN = int(os.environ.get("PROBE_GEN", "128"))
TMO = float(os.environ.get("AB_TIMEOUT", "12600"))
FILL = ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
        "the ledger grows one careful paragraph at a time. ")
body = {"model": os.environ.get("AB_MODEL", "qwen3.8-flash-next-test"),
        "max_tokens": GEN, "temperature": 0,
        "messages": [{"role": "user", "content": FILL * (CHARS // len(FILL) + 1)}]}
req = urllib.request.Request(URL.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json", "x-api-key": KEY,
                                      "Authorization": "Bearer " + KEY})
t0 = time.time()
try:
    with urllib.request.urlopen(req, timeout=TMO) as x:
        r = json.loads(x.read())
    u = r.get("usage", {})
    print("probe chars=%d prompt_tokens=%s completion_tokens=%s client_s=%.1f finish=%s"
          % (len(body["messages"][0]["content"]), u.get("prompt_tokens"),
             u.get("completion_tokens"), time.time() - t0,
             (r.get("choices") or [{}])[0].get("finish_reason")))
except urllib.error.HTTPError as e:
    print("probe http=%d client_s=%.1f body=%s" % (e.code, time.time() - t0, e.read()[:200]), flush=True)
    sys.exit(1)
except Exception as e:
    print("probe error=%s client_s=%.1f" % (type(e).__name__, time.time() - t0), flush=True)
    sys.exit(2)
