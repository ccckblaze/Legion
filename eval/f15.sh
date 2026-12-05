#!/bin/bash
# f15 - why does the NVFP4 boot hold hit_rate 0.46-0.58 where the UD boot holds 0.94 (AC922 S69.12)?
#
# f13 put both arms on the 4-card production shape, same binary, same argv, one checkpoint apart, and
# the pairing came back the way R5q predicted for prefill and WORSE than predicted for decode:
#
#   pp (median of two passes): nvf ahead in 5/5 bands, +0.8 % (8K) to +13 % (33K)
#   tg:                        nvf behind in 5/5 bands, -13 % (8K) to -20 % (20K/33K), NOT converging
#                             with depth the way the 2-card run did (-3.5 % at 90K there, -16 % at 64K here)
#
# and the memory plan says the format did deliver its capacity half: 12320 expert slots against the UD
# boot's 11130 (+10.7 %) in slightly FEWER GiB (31.75 vs 32.28). More slots, same budget, and the
# cache hit rate fell by nearly half. `hit_rate` is `hits/(hits+misses)` at one counter pair
# (src/residency/policy.rs:314/336), and the profile carries only an expert count and a version
# (STRP v1, refused on a count mismatch), so neither the metric nor the profile explains it away.
# A resident pool that is 10.7 % larger hitting 50 % is a POLICY problem, and a policy problem is
# fixable - which is the difference between NVFP4 shipping and NVFP4 being a capacity-only deal.
#
# Three single-variable boots, ladder only (no fullwindow - the number that matters is tg by band and
# the hit_rate line, both of which the ladder produces), each the f13 nvf arm minus one thing:
#
#   nf   LEGION_NVFP4_FUSED=0    - back to `mul_mat_id`: does the fused fetch change what counts as a
#                                  resident expert (gate/up/down taken as one unit instead of rows)?
#   ns   LEGION_NVFP4_STAGE=0    - no staging ring: does staging consume residency the UD path keeps?
#   np   --expert-profile stripped - does the profile (learned on the UD layout) mis-rank NVFP4 residency?
#
# Read each boot: `expert cache layers=49 slots=` and the hit_rate lines, then tg at c20k/c64k against
# the f13 nvf medians (38.0 / 25.8). A boot that returns UD-like hit_rate (>0.85) names the lever.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5; PORT=${F15_PORT:-8097}
BIN=${F15_BIN:-/data/work/legion/bin-ws.new}
PROFILE=/data/work/profiles/r5pair.bin
NVF=Qwen3.8-Flash-Next-NVFP4-00001-of-00003.gguf
TIER=/data/cache/conv-tier-f15
SUM=$OUT/summary-f15.txt; : > "$SUM"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$SUM"; }
export LB_API_KEY=$(bash -c 'source /data/work/legion/lane.env >/dev/null 2>&1; printf %s "${LEGION_API_KEY:-${LB_API_KEY:-}}"')
export LB_URL="http://127.0.0.1:$PORT"; export RT_LADDER=cross
export LB_MODEL=qwen3.8-flash-next-test
mkarm() { # mkarm <name> <env-exports> <strip>
  local n=$1 envx=$2 strip=$3
  cp lane.env "lane.env.f15_$n"
  { echo "# f15_$n $(date -Is) nvf minus one variable"
    echo "export LEGION_MODEL=$NVF"
    echo "export LEGION_BIN=$BIN"
    echo "export LEGION_PORT=$PORT"
    echo "export LEGION_HOST_BIND=127.0.0.1"
    echo "export LEGION_NVFP4_CACHE=1"
    printf '%s\n' "$envx"
    [ -n "$strip" ] && echo "export LEGION_STRIP=$strip"
    echo "export LEGION_EXTRA=\"\$LEGION_EXTRA --conv-disk $TIER --expert-profile $PROFILE --prefill-keep-cache 0 --prefill-staging-reuse true --prefill-chunk 4096\""
  } >> "lane.env.f15_$n"; }

say "f15 start port=$PORT bin=$(basename "$BIN") sha=$(sha256sum "$BIN" 2>/dev/null | cut -c1-8)"
rm -rf "$TIER"; mkdir -p "$TIER/blocks" "$TIER/states"
for arm in ${F15_ARMS:-nf ns np}; do
  case $arm in
    nf) mkarm nf "export LEGION_NVFP4_FUSED=0" ""; envtag="FUSED=0" ;;
    ns) mkarm ns "export LEGION_NVFP4_STAGE=0
export LEGION_NVFP4_FUSED=1" ""; envtag="STAGE=0 FUSED=1" ;;
    np) mkarm np "export LEGION_NVFP4_FUSED=1
export LEGION_NVFP4_STAGE=1" "--expert-profile"; envtag="no profile" ;;
    *) say "FATAL unknown arm $arm"; exit 2 ;;
  esac
  say "== $arm ($envtag)"
  ./legion-lane.sh 4 stop > /dev/null 2>&1; sleep 6   # S69.14: the previous arm leaves its engine up
  if ! LEGION_LANE_ENV="/data/work/legion/lane.env.f15_$arm" ./legion-lane.sh 4 start > "$OUT/f15-$arm.boot" 2>&1; then
    say "  BOOT-FAIL"; tail -8 "$OUT/f15-$arm.boot" | sed 's/^/   /' | tee -a "$SUM"; continue; fi
  lg=$(ls -t logs/legion-4-*.log | head -1); pid=$(pgrep -f "bin-.* serve" | head -1)
  say "  model=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -oE 'NVFP4' | head -1) env=[$(tr '\0' '\n' < /proc/$pid/environ | grep -E '^LEGION_NVFP4' | sort | tr '\n' ' ')] profile=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -c expert-profile) fused=$(grep -c 'expert fused: a scaled' "$lg")"
  grep -m1 -oE "expert cache layers=[0-9]+ slots=[0-9]+ gib=[0-9.]+" "$lg" | sed 's/^/   /' | tee -a "$SUM"
  timeout 1500 python3.11 eval/r5ktg.py > "$OUT/f15-$arm.p1" 2>&1; say "  ladder rc=$?"
  grep -E "^(c20k|c33k|c64k)" "$OUT/f15-$arm.p1" | sed 's/^/   /' | tee -a "$SUM"
  grep -aoE "hit_rate=[0-9.]+" "$lg" | sort -u | tail -4 | tr '\n' ' ' | sed 's/^/   /' | tee -a "$SUM"; echo | tee -a "$SUM"
  cp "$lg" "$OUT/f15-$arm.log"
  ./legion-lane.sh 4 stop > /dev/null 2>&1; sleep 5
done
say "f15 done"
say "chain -> f16 (the hydrate read-back pipe, S69.13)"
bash eval/f16.sh >> f5/run-night3.out 2>&1; say "f16 rc=$?"
