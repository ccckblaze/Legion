#!/bin/bash
# s89night.sh - one occupation of the lane answers both open questions, then production comes back.
#
#   s87 (4 cards): the loop cliff's first-token margin, its depth-stop sibling, and production's own
#                  shape as the control - plus the 4-card rung of the aggregate ladder on the control
#                  boot, because taking the lane twice for the same cards buys nothing.
#   s88 (6 cards): the same fixture on the translated geometry, including the C6 rung that a
#                  four-window budget cannot hold by definition.
# s87 leaves the lane down (S87_RESTORE=0) so production is interrupted once; s88 owns the return.
# Both scripts gate on a quiet production before touching it, so this is safe to fire and forget.
cd /data/work/legion || exit 2
S87_ARMS="${S87_ARMS:-L1 L1b L0}" S87_RESTORE=0 bash eval/s87l4.sh > f6/s89-L.log 2>&1
rc1=$?
echo "S89 s87 done rc=$rc1 $(date -Is)" >> f6/s89-L.log
S88_ARMS="${S88_ARMS:-B}" S88_RESTORE=1 bash eval/s88six.sh > f6/s89-B.log 2>&1
rc2=$?
{ echo "S89 s88 done rc=$rc2 $(date -Is)"
  curl -s -m 5 http://127.0.0.1:8090/health | grep -q ok && echo "S89 PROD-OK" || echo "S89 PROD-DOWN"; } >> f6/s89-L.log
