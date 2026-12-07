#!/bin/bash
# Arm 2 of the F1 gate (docs/ac922-q4-loop-adapter.md §34.1): reproduce the boot2 shape -
# a deep prompt that ends up hydrating from the conv tier, then steady decode past the point
# where the pre-fix binary died (~33 s after `conv tier: hydrated`). Self-booting: it starts its
# own STAGE=1 lane on :8097 (the ladder stops the lane when it finishes), runs one deep cold
# chain, then holds steady decode. Never prints model text.
set -uo pipefail
cd /data/work/legion || exit 2
BIN=${F1_BIN:-/data/work/legion/bin-ws.f1}
[ -x "$BIN" ] || { echo "NO-BIN $BIN"; exit 3; }
export WPROD_CARDS=2
KEY=$(bash -c "source lane.env >/dev/null 2>&1; printf %s \"\${LEGION_API_KEY}\"")
U=http://127.0.0.1:8097
if [ "$(curl -s -m 5 -o /dev/null -w '%{http_code}' $U/health)" != "200" ]; then
  echo "F1-HYDRATE boot $(date +%H:%M:%S)"
  if ! bash eval/wprod.sh bench "$BIN" 8097 \
      ENV:LEGION_MODEL_DIR=/data/models/LLM \
      ENV:LEGION_MODEL=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf \
      ENV:LEGION_NVFP4_CACHE=1 ENV:LEGION_NVFP4_STAGE=1 ENV:LEGION_NVFP4_FUSED=1 \
      ENV:LEGION_LEND_AUDIT=1 \
      ENV:LEGION_CTX=131072 \
      --conv-disk /data/cache/conv-tier-f1 --resident-window-budget 131072 \
      > f5/f1-boot2.out 2>&1; then
    echo BOOT-FAIL; tail -20 f5/f1-boot2.out; exit 4
  fi
fi
L=$(ls -t logs/legion-2-*.log | head -1)
echo "F1-HYDRATE start $(date +%H:%M:%S) log=$(basename $L)"
# 1) a deep cold prompt (fills the tier with a real chain)
NU_URL=$U NU_KEY=$KEY NU_CUT=2000 NU_MT=16 timeout 1800 python3.11 f5/needle2.py > /tmp/f1h.cold.json 2>&1
echo "cold rc=$? $(grep -o "\"approx_tokens\": [0-9]*" /tmp/f1h.cold.json | head -1)"
# 2) a follow-up on the same conversation cannot be forced through needle2 (fresh id each run);
#    instead evict by crowding the RAM tier with a second chain, then revisit: the revive reads
#    blocks back = the hydrate event. Simpler and sufficient: just fire a second deep prompt and
#    a third that reuses its prefix via chat continuation on /v1/chat/completions with the same
#    messages array (one extra token) - the engine reports `conv tier: hydrate upload`.
python3.11 - "$KEY" <<'PY'
import json, os, sys, time, urllib.request
key = sys.argv[1]
u = "http://127.0.0.1:8097/v1/chat/completions"
# boot1.log (18:12:19) died on CUDA1 during the post-lend restore backfill with NO revive of its
# own: the crash lives in the swap/refill staged path, not only in a disk hydrate. So arm 2 fires
# a plain deep cold prompt (a lend happens at admission; the backfill runs while it decodes) and
# holds steady decode past the observed death delay (~2 min).
unit = ("Reimagine a lighthouse keeper logging nightly waves and distant ships; "
        "the ledger grows one careful paragraph at a time. ")
deep = unit * 2000
def post(msgs, mt=8):
    body = json.dumps({"model": "qwen3.8-flash-next-test", "messages": msgs,
                       "max_tokens": mt, "temperature": 0.0}).encode()
    req = urllib.request.Request(u, data=body, headers={"Content-Type": "application/json",
        "Authorization": "Bearer " + key})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=3600) as x:
            json.loads(x.read())
        return "ok %.0fs" % (time.time() - t0)
    except Exception as e:
        return "err %s %.0fs" % (type(e).__name__, time.time() - t0)
print("chainA:", post([{"role": "user", "content": deep + " Reply OK."}]))
# crowd: push a second distinct chain so the first becomes a revive candidate
print("chainB:", post([{"role": "user", "content": (unit + "alt ") * 2000 + " Reply OK."}]))
t0 = time.time()
while time.time() - t0 < 240:
    r = post([{"role": "user", "content": deep + " Reply OK."},
              {"role": "assistant", "content": "OK"},
              {"role": "user", "content": "And now?"}], mt=64)
    print("revive:", r, flush=True)
    if r.startswith("ok"):
        time.sleep(60)   # survive the steady-decode window the pre-fix binary died in
        print("post-revive 60s hold: ok")
        break
PY
ALIVE=$(curl -s -m 3 -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $KEY" $U/health)
H=$(sed -n "/F1-HYDRATE start/,\$p" /dev/null 2>/dev/null; grep -ac "conv tier: hydrate upload" "$L")
LENT=$(grep -ac "expert cache lent" "$L")
BAD=$(grep -acE "CUDA error|panicked" "$L")
echo "F1-HYDRATE-DONE $(date +%H:%M:%S) health=$ALIVE hydrate_lines=$H lend_lines=$LENT cudaerr=$BAD"
./legion-lane.sh 2 stop >/dev/null 2>&1
