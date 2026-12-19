#!/bin/bash
# s100heat.sh - reference-repo lever #1 as a config-only arm: --expert-heat-pass-cap 0.
# Production runs cap 1 ("count an expert once per pass however many of the pass's tokens chose
# it", serve.rs:383), which flattens the T-fold heat a looped core's layers would otherwise
# accumulate; Strata's --loop-expert-weight default T makes the core's experts hotter on purpose
# (LOOP4HC.md: +4~5 % decode at a forced elastic budget, 86 % vs 77 % experts on the card).
# cap 0 = every routed (token, expert) pair counts, so the looped passes raise their own layers'
# heat twice. Same loop shape as s99 (MTP live, depth-stop 0): the only delta is the cap.
# Control: f6/s99 (C1 21.2, C2 26.4). Pairing reads tg and the expert-cache hit lines side by side.
set -uo pipefail
cd /data/work/legion || exit 2
CARDS=${S100_CARDS:-6}
RESTORE=${S100_RESTORE:-1}
LOOPDIR=/data/models/LLM/Looped-Qwen3.8-Flash-Next/mlx/default_t2
DRAFT_LOOP=/data/models/LLM/legion-models/mtp-qfn-loop64-Q8_0.gguf
TIER=/data/cache/conv-tier-s100h0
mkdir -p f6/s100
key() { grep -oE "sk-lm-[A-Za-z0-9:_-]+" /data/work/legion/lane.env | head -1; }
cp lane.env f6/s100/lane.env
export LEGION_LANE_ENV=/data/work/legion/f6/s100/lane.env
export PORT=8099 LEGION_PORT=8099 LEGION_HOST_BIND=127.0.0.1
export AB_URL=http://127.0.0.1:8099 LB_URL=http://127.0.0.1:8099
export AB_MODEL=qwen3.8-flash-next-test AB_TIMEOUT=3600
export LEGION_API_KEY=$(key) LB_API_KEY=$(key)
log() { echo "S100 $* $(date -Is)"; }
eng_pid() { pgrep -f "^/data/work/legion/bin.* serve" | head -1; }
drain() { local i b; for i in $(seq 1 30); do
    b=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2+0>1024{c++} END{print c+0}')
    [ "${b:-1}" = 0 ] && return 0; sleep 5; done; log "WARN $b card(s) still busy"; }
restore() {
  rc=$?; trap - EXIT
  bash legion-lane.sh "$CARDS" stop >/dev/null 2>&1; drain
  [ "$RESTORE" = 1 ] || { log "exit rc=$rc without restoring"; return; }
  unset LEGION_LANE_ENV PORT LEGION_PORT LEGION_HOST_BIND AB_URL LB_URL LEGION_API_KEY LB_API_KEY
  bash legion-lane.sh "$CARDS" restart > f6/s100.reprod.log 2>&1
  for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok && break; sleep 5; done
  curl -s -m 3 http://127.0.0.1:8090/health | grep -q ok \
    && { bash eval/parchive.sh "s100-back-rc$rc" /data/work/legion/lane.env 8090 2>&1 | tail -1; log "production back"; } \
    || log "PRODUCTION DOWN - f6/s100.reprod.log"
}
trap restore EXIT
wait_health() { for i in $(seq 1 260); do curl -s -m 3 "$1/health" | grep -q ok && return 0; sleep 5; done; return 1; }
vcount() { local from=$1; awk -v f="$from" 'index($0,f)>0,0' /dev/null; }

eng_pid >/dev/null && { bash legion-lane.sh "$CARDS" stop > f6/s100/stop.log 2>&1; drain; }
rm -rf "$TIER"; mkdir -p "$TIER"
BASE=$(python3.11 eval/prodbase.py f6/prod.argv.raw) || exit 4
LEGION_ARM="$BASE --loop $LOOPDIR --loop-depth 2 --spec-draft $DRAFT_LOOP --expert-heat-pass-cap 0 --conv-disk $TIER" \
  bash legion-lane.sh "$CARDS" restart > f6/s100/boot.log 2>&1 || { log "BOOTFAIL"; exit 5; }
wait_health "$AB_URL" || { log "NOHEALTH"; exit 6; }
LOG=$(ls -t logs/legion-$CARDS-*.log | head -1)
log "L2 up: $LOG looped=$(grep -acm1 'looped core' "$LOG")"

# ---- phase 1: shallow probes (under --mtp-window), three of them ----
MARK=$(wc -l < "$LOG")
python3.11 - <<'PY'
import json, os, urllib.request
k = os.environ["LEGION_API_KEY"]; u = os.environ["AB_URL"] + "/v1/chat/completions"
fill = "Explain cache locality in a storage engine, one careful paragraph at a time. " * 60
for i in range(3):
    body = {"model": "qwen3.8-flash-next-test", "max_tokens": 96, "temperature": 0,
            "messages": [{"role": "user", "content": fill + f" Round {i}: what changes at 10x scale?"}]}
    r = urllib.request.Request(u, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + k})
    with urllib.request.urlopen(r, timeout=600) as f:
        d = json.load(f)
    print("S100P shallow", i, "ctok", d["usage"]["completion_tokens"], "ptok", d["usage"]["prompt_tokens"])
PY
sleep 8
log "shallow verify lines: $(tail -n +$((MARK+1)) "$LOG" | grep -a 'decode step timing' | grep -oaE 'verify=(true|false)' | sort | uniq -c | tr '\n' ' ')"
tail -n +$((MARK+1)) "$LOG" | grep -a "decode step timing" | tail -4 > f6/s100/shallow.txt

# ---- phase 2: the deep ladder ----
for n in ${S100_NS:-1 2}; do
  log "L2 deep n=$n start"
  bash eval/6cap.sh $n 512 > "f6/s100/6cap-n$n.log" 2>&1; rc=$?
  fw=$(ls -t f6/fw*.fw 2>/dev/null | head -1); [ -n "$fw" ] && mv -f "$fw" "f6/s100/fwL2-n$n.fw"
  sm=$(ls -t f6/fw*.samples 2>/dev/null | head -1); [ -n "$sm" ] && mv -f "$sm" "f6/s100/fwL2-n$n.samples"
  grep -aE "RESULT|FULLWINDOW|sum_tg" "f6/s100/fwL2-n$n.fw" 2>/dev/null | tail -6 | cut -c1-160 | sed "s|^|S100  n$n |"
  log "L2 n=$n rc=$rc"
done
MARK2=$(grep -ac "" "$LOG")
log "deep verify lines (this boot total): $(grep -a 'decode step timing' "$LOG" | grep -oaE 'verify=(true|false)' | sort | uniq -c | tr '\n' ' ')"
grep -a "decode step timing" "$LOG" | tail -6 > f6/s100/deep.txt
log "s100 chain done"
