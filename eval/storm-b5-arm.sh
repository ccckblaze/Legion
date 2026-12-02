#!/bin/bash
# AC922 #459.38: the two knobs upstream's grid work gives us, and whether the bump itself is free.
#
# Batch 3 priced the scheduling family (all no-ops or losses), batch 4 measures d (the busy
# fraction), the Volta state move and the OS placement. What is left that is not a scheduling guess
# is the prompt-step shape: --prompt-step-grid cuts a prompt chunk on a grid so the chunk ends are
# those of N-token steps with fewer of them, and --legion-router is what unlocks the fold of a
# prompt's long last part into the cells before it (lm.rs:6515, gate = every main-pass MoE router's
# logits come from Legion's kernel). Both already exist in bin-hol (anatomy 28), so the arms below
# are not waiting on the bump; the bump is in them for the OTHER reason, d4785860, which stops a
# failed host read from leaving a RAM slot naming an expert it does not hold.
#
# Controls first, adjacent, so a bump regression is readable before any knob is priced:
#   B5-hol   production binary (bin-hol @f63f3aa), production shape
#   B5-bump  bump binary (dev4), production shape   -> the regression gate (must tie B5-hol)
# Then the knobs on the bump binary:
#   B5-grid / B5-router / B5-both
#
# --paged-quant-decode is NOT an arm: it is dead on this model (anatomy 28 - qwen4 overrides
# Arch::paged_for without consulting Model::paged_decode, and every attention layer is QSA).
set -u
SRC=${SRC:-/data/work/legion-src-tier}
FW=$SRC/eval/fw-ladder.sh
HOL=${HOL:-/data/work/legion/bin-hol}
BUMP=${BUMP:-/data/work/legion/bin-bump}
WIN=${WIN:-131000}
GEN=${GEN:-2048}
N=${N:-8}
BASE_SEED=${BASE_SEED:-20261202}
SEED=${SEED:-/data/work/expert-profile-legion.bin}
ENV_BASE=${ENV_BASE:-RUST_LOG=info,legion::engine::lm::host_time=debug}
MON=${MON:-$SRC/eval/nest-sample.sh}
TIMING=${TIMING:-0}
GRID=${GRID:-24576}   # 3 x --max-batch-tokens 8192: one graph kept per prompt-step size

run() { # name bin extra-flags extra-env
  local arm=$1 bin=$2 extra=$3 armenv=$4
  if [ -n "${SI_ONLY:-}" ] && ! echo " $SI_ONLY " | grep -q " $arm "; then
    echo "[$(date -Iseconds)] skip $arm (not in SI_ONLY)"; return 0
  fi
  local tier=/data/cache/conv-tier-$(echo "$arm" | tr -cd 'a-z0-9' | tr 'A-Z' 'a-z')
  local prof=/data/work/legion/profile-$(echo "$arm" | tr -cd 'a-z0-9' | tr 'A-Z' 'a-z').bin
  rm -rf "$tier"; mkdir -p "$tier"
  cp -f "$SEED" "$prof" || { echo "[$(date -Iseconds)] ABORT no seed profile"; return 1; }
  echo "[$(date -Iseconds)] === $arm bin=$(basename "$bin") extra='$extra $armenv' prof=$prof ==="
  [ -x "$MON" ] && bash "$MON" start "/data/work/legion/$arm.nest" >/dev/null 2>&1
  LD_ARM="$arm" LD_CARDS=4 LD_PORT=8099 LD_BIN="$bin" LD_TIER="$tier" \
    LD_WIN="$WIN" LD_GEN="$GEN" LD_SEQ="$N" \
    LD_EXTRA="$extra --expert-profile $prof" LD_TIMING="$TIMING" \
    LD_ENV="$ENV_BASE $armenv" CS_SEED="$BASE_SEED" bash "$FW" < /dev/null 2>&1 | tail -3
  [ -x "$MON" ] && bash "$MON" stop >/dev/null 2>&1
  local log=/data/work/legion/$arm.log
  [ -f "$log" ] && echo "SHAPE $arm $(python3 "$SRC/eval/revivehit.py" "$log")"
}

gate() { # regress-beyond-this-fraction between two SHAPE json files
  python3 - "$1" "$2" <<'PY'
import json, sys
def agg(p):
    for line in open(p):
        if line.startswith("SHAPE "):
            return float(json.loads(line.split(" ", 2)[2])["agg_tok_s_life"])
    return None
a, b = agg(sys.argv[1]), agg(sys.argv[2])
if a is None or b is None:
    print("GATE cannot read both controls"); sys.exit(1)
d = 100.0 * (b - a) / a
print("GATE hol %.2f -> bump %.2f (%+.1f%%) limit -8%%" % (a, b, d))
sys.exit(0 if d >= -8.0 else 2)
PY
}

: > /data/work/legion/b5-hol.jsonl
: > /data/work/legion/b5-bump.jsonl
run "B5-hol" "$HOL" "" "" | tee -a /data/work/legion/b5-hol.jsonl
run "B5-bump" "$BUMP" "" "" | tee -a /data/work/legion/b5-bump.jsonl
if ! gate /data/work/legion/b5-hol.jsonl /data/work/legion/b5-bump.jsonl; then
  echo "[$(date -Iseconds)] STOP bump regresses the production binary; knobs not priced"
  exit 3
fi
run "B5-grid" "$BUMP" "--prompt-step-grid $GRID" ""
run "B5-router" "$BUMP" "--legion-router" ""
run "B5-both" "$BUMP" "--prompt-step-grid $GRID --legion-router" ""
echo "[$(date -Iseconds)] B5-DONE"
