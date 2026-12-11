#!/bin/bash
# s85chain2.sh - complete the EOS-cliff bisect on the dev lane, after s85r finishes.
#  arm "revive"     : the post-restart boot (same spec-mtp loop shape) - the full variant matrix
#                     the 21:12 run lost to the restart; also writes the rp-fit text cache.
#  arm "x_specnone" : same shape, --spec none          -> is the loop64 draft part of the cliff?
#  arm "x2_band"    : --spec-depth-stop 65536 (the pre-12-09 band gate) -> band gate as a fix?
# Single variable per arm, same binary (bin-pkey), same conv-tier. Prints digests only.
cd /data/work/legion || exit 2
export LEGION_LANE_ENV=/data/work/legion/lane.env.dev
export PORT=8099 AGG_URL=http://127.0.0.1:8099
key() { sed -n 's/^export \(LEGION_API_KEY\|LB_API_KEY\)=//p' lane.env.dev lane.env 2>/dev/null | head -1 | tr -d '"'; }
export LB_API_KEY=$(key) LEGION_API_KEY=$(key)
export AGG_MODEL=qwen3.8-flash-next-test
CAP="--conv-disk /data/cache/conv-tier-s85q --resident-window-budget 1056768 --kv-host-tokens 1114112"
up() { for i in $(seq 1 240); do curl -s -m 3 http://127.0.0.1:$PORT/health | grep -q ok && return 0; sleep 5; done; return 1; }

arm() {
  tag=$1; shift
  echo "=== ARM $tag begin $(date -Is)"
  if [ "$tag" = "revive" ]; then
    up || { echo "ARM-NOHEALTH $tag"; return 1; }
  else
    LEGION_ARM="$CAP $*" bash legion-lane.sh 4 restart > f6/$tag.boot.log 2>&1 \
      || { echo "BOOT-FAIL $tag"; tail -5 f6/$tag.boot.log; return 4; }
    up || { echo "NOHEALTH $tag"; return 5; }
  fi
  RP_OUT=/data/work/legion/f6/needlereplay-$tag.jsonl python3.11 -u eval/needlereplay.py > f6/needlereplay-$tag.log 2>&1
  echo "ARM $tag rc=$? $(date -Is)"
  grep -hE "^(frac|  (plain|ignore_eos|temp07|tail1u))" f6/needlereplay-$tag.log | cut -c1-150
}

for i in $(seq 1 120); do grep -q S85R-DONE f6/s85r.log && break; sleep 20; done
grep -q S85R-DONE f6/s85r.log || { echo "CHAIN2-ABORT s85r unfinished after 40min"; exit 6; }
arm revive
arm x_specnone --spec none
arm x2_band --spec-depth-stop 65536
echo CHAIN2-DONE $(date -Is)
