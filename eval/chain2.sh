#!/bin/bash
# chain1 收工后补两件事:
#  (1) ps1s = oom-ps1 串行阶梯(无 PAR) => 与 X1/X2/X3 严格同形(复活形)对照
#  (2) 胜者复测: 对 X1..X3 中 C4 最优臂再跑一遍, 给同 boot 二次量尺(§430 摆幅纪律)
cd /data/work/legion || exit 2
while ! grep -q "CHAIN1-DONE" f5/chain1.out 2>/dev/null; do sleep 30; done
echo "$(date +%H:%M:%S) chain1 done; start ps1s"
AGG_SEED=81234567 eval/oomladder.sh ps1 > f5/oomladder-ps1s.out 2>&1
echo "$(date +%H:%M:%S) end ps1s"; grep -E "^oom-ps1:" f5/oom-ps1.txt | tail -5
echo "$(date +%H:%M:%S) CHAIN2-DONE"
