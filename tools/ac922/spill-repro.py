# §48 repro: fire long COLD prompts at the dev lane so a prompt step's compute buffer has to spill.
# Content is unique per block on purpose: repeated filler is deduplicated by the block chain, which
# showed up as a 14,000 tok/s "cold" prefill - a warm run wearing a cold hat.
import hashlib, json, os, threading, time, urllib.request

URL = os.environ.get("AB_URL", "http://127.0.0.1:8096")
KEY = os.environ.get("LEGION_API_KEY", "")
MODEL = os.environ.get("AB_MODEL", "qwen3.8-flash-next-test")
N = int(os.environ.get("N", "2"))
TOK = int(os.environ.get("TOK", "200000"))
GEN = int(os.environ.get("GEN", "64"))
SALT = os.environ.get("AB_SALT", str(int(time.time())))


def payload(rows):
    out = []
    for i in range(rows):
        h = hashlib.sha256(("%s-%d" % (SALT, i)).encode()).hexdigest()
        out.append("Log %06d: %s %s swell %d bearing %d knots %d.\n"
                   % (i, h[:16], h[16:32], i % 97, (i * 7919) % 360, (i * 31) % 61))
    return "".join(out)


def post(text, tag):
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "temperature": 0, "max_tokens": GEN, "stream": False}
    hd = {"Content-Type": "application/json"}
    if KEY:
        hd["Authorization"] = "Bearer " + KEY
    t0 = time.time()
    try:
        req = urllib.request.Request(URL + "/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers=hd)
        with urllib.request.urlopen(req, timeout=5400) as x:
            d = json.loads(x.read().decode())
        u = d.get("usage") or {}
        tm = d.get("timings") or {}
        det = u.get("prompt_tokens_details") or {}
        print("%s ok prompt=%s cached=%s gen=%s wall=%.1f pp=%.1f tg=%s" % (
            tag, u.get("prompt_tokens"), det.get("cached_tokens"), u.get("completion_tokens"),
            time.time() - t0, tm.get("prompt_per_second") or 0,
            tm.get("predicted_per_second")), flush=True)
    except Exception as e:
        print("%s FAIL %s wall=%.1f" % (tag, type(e).__name__ + " " + str(e)[:200],
                                       time.time() - t0), flush=True)


def count(text):
    # One cheap probe to learn this content's tokens per line, so the payload is the length asked
    # for: hex-heavy lines tokenize at ~53 tokens a line, and guessing from characters gave a 400.
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}],
            "max_tokens": 1, "temperature": 0}
    hd = {"Content-Type": "application/json"}
    if KEY:
        hd["Authorization"] = "Bearer " + KEY
    req = urllib.request.Request(URL + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=hd)
    with urllib.request.urlopen(req, timeout=900) as x:
        return json.loads(x.read().decode())["usage"]["prompt_tokens"]


CAL = 20
per = count(payload(CAL)) / CAL
rows = max(1, int(TOK / per))
body = payload(rows)
print("calibration=%.2f tokens/line rows=%d chars=%d want_prompt_tokens=%d"
      % (per, rows, len(body), TOK), flush=True)
threads = []
for i in range(N):
    th = threading.Thread(target=post, args=(body + "\nSession %d end. One line summary.\n" % i, "s%d" % i))
    th.start()
    threads.append(th)
    time.sleep(0.7)
for th in threads:
    th.join()
print("REPRO-DONE salt=%s" % SALT, flush=True)
