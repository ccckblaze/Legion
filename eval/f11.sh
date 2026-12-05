#!/bin/bash
# f11 - the admission ceiling is the doctrine, so measure it as a curve, not as a setting.
#
# The lane's rule is "one full window per card": on 4 cards, 4 concurrent 262144-token windows, and
# the number the deliverable quotes is the per-row tg each of those 4 holds. The engine's own help
# says what happens when that ceiling is lifted: "the full-window four-way split collapsed to
# 1.5 tok/s a row when a third 262144 window entered beside two" - a window's rows share steps, and
# a step's size changes what a row advances, so the ceiling is a *rate* guarantee, not a capacity
# one. Production runs `--resident-window-budget 1310720` = five full windows, which is one more
# than the doctrine allows on 4 cards.
#
# Rows also ride beside prompts (S68: `prefilling` vetoes the pipelined window), so a 5th admitted
# window costs the 4 in-window rows more than the 5th earns. Whether that is true at this shape is
# what the arms read; the fixture is byte-exact (`fullwindow.py`, prompt + gen = 262144), which is
# also the deliverable's wording.
#
#   b5  production's budget (1310720) - the control, and the shape f9 just measured at n=2/n=4
#   b4  1048576: exactly 4 windows, the doctrine
#   b3  786432: three windows, so a 4th queues - the price of holding the rate
#   h2    production's budget + `--kv-host-tokens 2097152` (8 full windows of host KV)
#   h2cc  h2 + `--conversation-cache-mib 65536` (the RAM the chains need to be kept in)
# Each arm: n=4 (the deliverable), then n=5 (the over-subscription the ceiling is meant to refuse),
# and `--resident-window-starve` left at production's 600 s so a queue cannot hide a collapse.
# Non-bitwise through #49 (rows decoded together share steps), so a winner is gated, not adopted.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=/data/work/legion/f5; PORT=${F11_PORT:-8097}
BIN=${F11_BIN:-/data/work/legion/bin-hgate}
SUM=$OUT/summary-f11.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export AB_URL="$LB_URL"; export LB_MODEL=qwen3.8-flash-next-test
export AGG_URL="$LB_URL"; export AGG_MODEL="$LB_MODEL"
englog() { ls -t logs/legion-4-*.log 2>/dev/null | head -1; }
# S69.2: the tier is pinned and per-node, so the only risk of a bigger number is that it is paid
# for by squeezing something else on node0. Read both sides every arm: what is unevictable, and what
# each node has free/mapped (the 26.8 GiB ngram table is file-backed and the box has no swap).
memsample() { # memsample <arm> <tag>
  local pid n; pid=$(pgrep -f "bin-.* serve" | head -1)
  { printf "MEM %s/%s:" "$1" "$2"
    awk -F"[: ]+" '/^Unevictable:|^Mlocked:/{printf " %s=%.1fGi", $1, $2/1048576}' /proc/meminfo
    for n in 0 8; do
      awk -v N=$n '$3=="MemFree:"||$3=="Mapped:"||$3=="FilePages:"{printf " n%s.%s=%.1fG", N, $3, $4/1048576}' \
        /sys/devices/system/node/node$n/meminfo 2>/dev/null
    done
    echo; } 2>&1 | tee -a "$SUM" | sed "s/^/   /"
  [ -n "$pid" ] && numastat -p "$pid" 2>/dev/null | awk '/^Total/{print "   NUMAP " $0}' | tee -a "$SUM"
}

armflags() { case $1 in
    b5) echo "--resident-window-budget 1310720" ;;
    b4) echo "--resident-window-budget 1048576" ;;
    b3) echo "--resident-window-budget 786432" ;;
    # S69.2: this wave reads capacity, not just admission. Dec-4's A1 calibration ran n=4 on the
    # SAME flag (1179648 = 4.5 windows) and its warm replays HIT: ttft 3.56-3.71 s, sum_tg 97.8.
    # Today's f9 ran fw2 before fw4 in one boot, so six chains (1.57M tokens) were live against a
    # tier of 1.18M and every warm replay came back `cached_tokens=0` at 187-196 s.
    # => 4.5 windows is enough for exactly four and has no room for a fifth -- and the fifth is
    # always there in production (the calibration passes, the boot's earlier arms, any real agent
    # conversation). So the finding is not "the tier is too small to work", it is "the tier is too
    # small to stay warm once anything else arrives", which is the normal production shape.
    # h15 (6 windows) is the arm that fits the RAM as it lies: the tier is per-GPU-local
    # (`nodes=[0,0,8,8]`), so 6 x 2.66 GiB = 15.6 GiB comes from node0, which has 16.5 free.
    # h2 (8 windows) wants 20.9 GiB from node0 and must lean on the reclaimable page cache instead
    # (the 26.8 GiB ngram table is `r--s` file-backed, and the box has no swap) -- which is why
    # every arm below also reads the tier line and Unevictable, and not tg alone.
    h15) echo "--kv-host-tokens 1572864" ;;
    # S69.4: the lane always passes --kv-host-tokens (legion-lane.sh:80 substitutes 786432 when
    # lane.env leaves it empty), so the engine's own rule - per node MemFree plus the reclaimable
    # page cache less max(16 GiB, 10 %) - has never sized this tier. It is the only setting that
    # follows the DIMM asymmetry (node0 192 GiB / node8 261 GiB) instead of fighting it, and it is
    # bitwise-neutral: a memory budget, not a numerics change. Stripping the flag is the only way
    # to reach it, so the arm asserts the boot really lost it (see the VOID check below).
    hauto) echo "ENV:LEGION_STRIP=--kv-host-tokens" ;;
    h2) echo "--kv-host-tokens 2097152" ;;
    h2cc) echo "--kv-host-tokens 2097152 --conversation-cache-mib 65536" ;;
    *) return 1 ;; esac; }
say "f11 start port=$PORT bin=$BIN sha=$(cat ${BIN}.sha 2>/dev/null | cut -c1-8)"
# S69.2 order: h15 is the candidate (6 windows, fits node0), b5 is the control with the
# cold= counter (f9's numbers came from a boot without it), b4 is the doctrine at 4.
# h2/h2cc (8 windows) are deferred to the day: node0 has 16.4 free and they need 20.9.
for arm in ${F11_ARMS:-h15 hauto b5 b4}; do
  flags=$(armflags "$arm") || { say "FATAL unknown arm $arm"; exit 2; }
  say "== $arm flags=[$flags]"
  if ! bash eval/wprod.sh bench "$BIN" "$PORT" $flags > "$OUT/$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(englog); say "  up log=$lg"
  # A config arm that silently kept the old value measures the control and calls it the candidate.
  # Prove the flag is where the arm put it, from the argv the kernel has, and void the arm if not.
  apid=$(pgrep -f "bin-.* serve" | head -1)
  argv=$(tr '\0' ' ' < "/proc/$apid/cmdline" 2>/dev/null)
  kvn=$(printf %s "$argv" | sed -n 's/.*--kv-host-tokens \([0-9]\+\).*/\1/p')
  if [ "$arm" = hauto ]; then
    if printf %s "$argv" | grep -q -- "--kv-host-tokens"; then
      say "  VOID: the boot still carries --kv-host-tokens=$kvn, LEGION_STRIP did not reach it"; continue
    fi
    say "  stripped: the tier is the engine's own sizing"
  elif [ "$kvn" != "$(printf %s "$flags" | sed -n 's/.*--kv-host-tokens \([0-9]\+\).*/\1/p')" ] \
       && printf %s "$flags" | grep -q -- "--kv-host-tokens"; then
    say "  VOID: asked for $(printf %s "$flags" | sed -n 's/.*--kv-host-tokens \([0-9]\+\).*/\1/p'), boot has $kvn"; continue
  fi
  grep -m1 -E "resident window" "$lg" | cut -c1-180 | sed 's/^/   /' | tee -a "$SUM"
  # A repeated occurrence of a clap flag takes the last value, but the boot line is the
  # only proof the arm really got its size: read it, and call the arm void if it does not.
  grep -m1 -E "KV cache: a host tier" "$lg" | cut -c1-150 | sed 's/^/   /' | tee -a "$SUM"
  grep -m1 -E "conversation cache|CC " "$lg" | cut -c1-150 | sed 's/^/   /' | tee -a "$SUM"
  memsample "$arm" boot
  for n in ${F11_NS:-4 5}; do
    timeout 3600 python3.11 eval/fullwindow.py run --n $n --gen 512 --total 262144 > "$OUT/$arm-n$n" 2>&1
    say "  n=$n rc=$?"; grep -E "^(FULLWINDOW|calib|target)" "$OUT/$arm-n$n" | tail -3 | sed 's/^/   /' | tee -a "$SUM"
    python3.11 - "$OUT/$arm-n$n" <<'PY' 2>&1 | sed 's/^/   /' | tee -a "$SUM"
import json, sys
for line in open(sys.argv[1]):
    line = line.strip()
    if line.startswith("{"):
        d = json.loads(line)
        t = d.get("ttft") or []
        # A warm replay that hit costs 3-7 s; one that was evicted pays a whole cold prefill,
        # which at this shape is 187-196 s. The ttft column IS the tier capacity meter.
        cold = sum(1 for x in t if x and x > 60.0)
        print("RESULT n=%s tg=%s sum=%.1f ttft=%s cold=%d/%d ctok=%s edge=%s/%s" % (
            d["n"], d.get("tg"), d.get("sum_tg") or 0.0, d.get("ttft"),
            cold, len(t), d.get("ctok"), d.get("held_edge"), d["n"]))
PY
    sleep 10
  done
  memsample "$arm" after
  timeout 1800 python3.11 eval/aggarm.py "f11-$arm" 131072 300 > "$OUT/$arm.agg" 2>&1
  say "  aggarm rc=$?"; grep -E "^f11-$arm C" "$OUT/$arm.agg" | sed "s/^/   /" | tee -a "$SUM"
  cp "$lg" "$OUT/$arm.log"
  python3.11 eval/deepprobe.py "$OUT/$arm.log" 200000 2>&1 | sed -n 1,14p | sed 's/^/   /' | tee -a "$SUM"
  python3.11 tools/ac922/f4bill.py "$OUT/$arm.log" 2>&1 | sed 's/^/   /' | tee -a "$SUM"
  # S69.7: the same veto bill as f10, so a capacity arm that changes what is decode-ready is read
  # against the bill and not only against tg. Absent when the boot has no step timing - harmless.
  if grep -q "decode window formation" "$OUT/$arm.log"; then
    grep "decode window formation" "$OUT/$arm.log" | \
      sed 's/.*veto_prefilling=\([0-9]*\) veto_lend=\([0-9]*\) veto_cache=\([0-9]*\) veto_geometry=\([0-9]*\) veto_shape=\([0-9]*\) formed=\([0-9]*\).*single_seq_steps=\([0-9]*\) subgroup_steps=\([0-9]*\) max_decoding=\([0-9]*\)/\1 \2 \3 \4 \5 \6 \7 \8 \9/' | \
      awk '{p+=$1;l+=$2;c+=$3;g+=$4;s+=$5;f+=$6;si+=$7;sg+=$8;if($9>md)md=$9;n++} END{printf "   formation BOOT n=%ds prefilling=%d lend=%d cache=%d geom=%d shape=%d formed=%d single=%d subgroup=%d maxdec=%d\n", n,p,l,c,g,s,f,si,sg,md}' | tee -a "$SUM"
  fi
  # The tier as the engine actually sized it (S69.4: nodes=[0,0,8,8] means node0 pays half of it).
  grep -m1 "a host tier past the device blocks" "$OUT/$arm.log" | \
    sed -n 's/.*device_tokens=\([0-9]*\) host_tokens=\([0-9]*\).*host_gib=\([0-9.]*\) nodes=\(\[[^]]*\]\).*/   tier BOOT device=\1 host=\2 gib=\3 nodes=\4/p' | tee -a "$SUM"
  sleep 8
done
if [ "${F11_RESTORE:-1}" = 1 ]; then
  bash eval/wprod.sh restore > "$OUT/restore-f11" 2>&1
  say "production: $(grep -m1 PROD-HEALTH "$OUT/restore-f11" 2>/dev/null || tail -3 "$OUT/restore-f11")"
fi
say "f11 done"
