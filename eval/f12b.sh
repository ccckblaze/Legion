#!/bin/bash
# Superseded by S69.11: f13s empty-tier ud arm falsified both axes f12b was built to bisect
# (the 512 GiB cap and the binary). The queue now runs the two waves the source names:
# f14 (spaced-slot quota / dump stride) then f15 (why NVFP4 residency hits 50 % where UD hits 94 %).
bash /data/work/legion/eval/f14.sh
bash /data/work/legion/eval/f15.sh
