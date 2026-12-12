#!/bin/bash
# D 臂: X3 形状 + 空 conv-disk + LEGION_DEBUG_STEP_TIMING=1, 用 coldstorm 复现"4 条全新满窗同时进"的塌方形,
# 事后从同一 boot 日志读 formation bill 的归因配比 + deepprobe 的 tg-by-others。
set -uo pipefail
cd /data/work/legion || exit 2
LANE=./legion-lane.sh; PORT=8099; KEY="${KEY:-$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" ${LEGION_LANE_ENV:-/data/work/legion/lane.env} | head -1)}"
OUT=/data/work/legion/f5; LOGD=/data/work/legion/logs
ARM=${1:-d1}; N=${2:-4}; WIN=${WIN:-262144}
CD=/data/cache/conv-tier-d-$ARM
ARMDIR=$OUT/d-$ARM; rm -rf "$ARMDIR"; mkdir -p "$ARMDIR"
SUM=$ARMDIR/sum.txt; say(){ echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
sed -e "s#--conv-disk /data/cache/conv-tier-prod-nvf#--conv-disk $CD#" lane.env > "lane-$ARM.env"
cat >> "lane-$ARM.env" <<EOF
export LEGION_PORT=$PORT
export LEGION_HOST_BIND=127.0.0.1
export LEGION_DEBUG_STEP_TIMING=1
# The X3 promotion candidate. D_EXTRA appends whatever the ladder just adopted (async, nofill)
# so the storm measures the shape that will actually boot, not a stale one.
export LEGION_EXTRA="\$LEGION_EXTRA --prefill-slots 1 --spec-depth-stop 0 --mtp-window 32768 --spec-max-rows 8 --spec-gate-cost-model false ${D_EXTRA:-}"
EOF
# The NVFP4 delivery levers are environment, not argv (`experts.rs:66`): a scaled cache only lends
# its slots to prompt steps, and only a fused stack computes the expert products on the batched op,
# with LEGION_NVFP4_STAGE / LEGION_NVFP4_FUSED. An arm that means to measure the delivery path has to
# be able to set them, so pass raw exports through rather than hand-editing the generated env file.
[ -n "${D_ENVS:-}" ] && echo "$D_ENVS" >> "lane-$ARM.env"
# D_BIN: the candidate binary. A mechanism arm has to be bootable against the control arm's own
# `LEGION_BIN` line, or the comparison measures lane.env's default twice.
[ -n "${D_BIN:-}" ] && echo "export LEGION_BIN=$D_BIN" >> "lane-$ARM.env"
rm -rf "$CD"; mkdir -p "$CD"
say "arm=$ARM shape=X3 tier=$CD (empty => guaranteed cold storm)"
LEGION_LANE_ENV="lane-$ARM.env" "$LANE" 4 stop >>"$SUM" 2>&1; sleep 5
LEGION_LANE_ENV="lane-$ARM.env" "$LANE" 4 start > "$ARMDIR/boot" 2>&1 || { say BOOT-FAIL; tail -5 "$ARMDIR/boot" | tee -a "$SUM"; exit 1; }
for _ in $(seq 1 240); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' && break; sleep 5; done
curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"status":"ok"' || { say NO-HEALTH; exit 1; }
ML=$(ls -t "$LOGD"/legion-4-*.log | head -1); POS=$(wc -l < "$ML")
say "up log=$ML at line $POS"
export LB_URL="http://127.0.0.1:$PORT" LB_API_KEY=$KEY LB_MODEL=qwen3.8-flash-next-test
export CS_SEED=${CS_SEED:-20261208} AB_TIMEOUT=${AB_TIMEOUT:-5400}
python3.11 eval/coldstorm.py "$WIN" "$N" "$ARM" >> "$SUM" 2>&1
# A storm whose streams errored is not a result: d1 on 2026-12-09 "finished" in 4.7 s with
# errs=4 because an exact-window prompt is over the context once the template and the
# completion are counted, so the engine 400'd every admission. Read the fixture's own tally.
ERRS=$(tail -1 "$LOGD/coldstorm-$ARM.jsonl" 2>/dev/null | sed -n 's/.*"errs": *\([0-9]*\).*/\1/p')
say "storm finished errs=${ERRS:-?}"
# The memory-plan overrun is what kills the boot (a step buffer going to unified memory, then the
# next `cuMemCreate` abort), and the refill window is the shape that triggers it: an arm that never
# opened a window proves nothing, so both counts go beside `errs`.
say "log: spill=$(grep -c "out of VRAM" "$ML") refill=$(grep -c "waits for the restore's slot refill" "$ML") deepwin=$(grep -c "slot refill deep=true" "$ML") restored=$(grep -c "restored, refilling" "$ML") cuda_err=$(grep -c "CUDA error" "$ML") done=$(grep -cE "request done prompt_tokens=[0-9]{6}" "$ML") lends=$(grep -c "expert cache lent to a long" "$ML")"
[ "${ERRS:-1}" = 0 ] || { say STORM-FAIL; exit 1; }
tail -n +$((POS+1)) "$ML" > "$ARMDIR/bootlog.log"
python3.11 - "$ARMDIR/bootlog.log" <<'PY' >> "$SUM" 2>&1
import re,sys,collections
keys=["veto_prefilling","veto_lend","veto_cache","veto_geometry","veto_shape","formed","starved_seq_steps","single_seq_steps","subgroup_steps"]
tot=collections.Counter(); bills=0; peak=0
for ln in open(sys.argv[1],errors="ignore"):
    if "decode window formation" not in ln: continue
    bills+=1
    for k in keys:
        m=re.search(k+r"=(\d+)",ln)
        if m: tot[k]+=int(m.group(1))
    m=re.search(r"max_decoding=(\d+)",ln)
    if m: peak=max(peak,int(m.group(1)))
print("BILL bills=%d peak_decoding=%d"%(bills,peak), {k:tot[k] for k in keys if tot[k]}, flush=True)
PY
[ "$(grep -o "BILL bills=[0-9]*" "$SUM" | tail -1)" = "BILL bills=0" ] && \
  say "WARN no formation bills - LEGION_DEBUG_STEP_TIMING not in effect on this boot"
python3.11 eval/deepprobe.py "$ARMDIR/bootlog.log" 100000 >> "$SUM" 2>&1
say "done"
