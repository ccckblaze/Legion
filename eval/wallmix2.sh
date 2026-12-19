#!/bin/bash
# wallmix2.sh - the share ladder on a steady mixed shape, inside the boot wallmix.sh left running.
#
# Pass 1 used 2 x 131 K cold prompts, and in the unarmed round both prompts landed after 88 s and
# 183 s: the last ~57 s of that box was a clean decode-only window, so its credit rate is a blend of
# two shapes while the armed box never left the mixed one. Here the cold prompts are the full 262 K,
# which no arm lands inside 240 s, so every box is the same steady shape, and the arms are 0/45/0/20
# to see whether the transfer has a positive slope below the shipped 90.
#
# It reuses the boot that pass 1 started (same tier, same cache fill, same gates) and only moves the
# share file, so the comparison inside this pass is paired the same way.
set -uo pipefail
cd /data/work/legion || exit 2
OUT=f5/wallmix
KEY=$(grep -oE "sk-lm-[A-Za-z0-9:_-]+" lane.env | head -1)
PORT=${WM_PORT:-8097}
SHARE_FILE=${WM_SHARE_FILE:-/tmp/legion-wshare}
curl -s -m 5 http://127.0.0.1:$PORT/health | grep -q '"status":"ok"' || { echo "no engine on $PORT"; exit 5; }
echo 0 > "$SHARE_FILE"
export WM_URL=http://127.0.0.1:$PORT WM_KEY=$KEY WM_MODEL=qwen3.8-flash-next-test
export WM_OUT=$OUT/rounds2.json WM_SHARE_FILE=$SHARE_FILE
export WM_ARMS=${WM_ARMS:-0,45,0,20} WM_BOX=${WM_BOX:-240} WM_SEED=${WM_SEED:-20261214}
export WM_N_DEC=${WM_N_DEC:-2} WM_DEC_WIN=${WM_DEC_WIN:-65536}
export WM_N_COLD=${WM_N_COLD:-2} WM_COLD_WIN=${WM_COLD_WIN:-262144}
echo "$(date +%H:%M:%S) WM2 ladder start arms=$WM_ARMS cold=$WM_COLD_WIN box=$WM_BOX" | tee -a "$OUT/bill2.txt"
python3.11 -u eval/wallmix.py 2>&1 | tee -a "$OUT/bill2.txt"
echo "$(date +%H:%M:%S) WM2 DONE" | tee -a "$OUT/bill2.txt"
