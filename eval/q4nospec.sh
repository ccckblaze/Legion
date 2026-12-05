#!/bin/bash
# q4nospec - the q4 arm without the speculative pass: isolates the fused MTP head from the
# greedy-reproducibility question. Same 4-card shape, port 8097.
set -uo pipefail
cd /data/work/legion || exit 2
case ${1:-start} in
  start)
    bash eval/wprod.sh bench /data/work/legion/bin-q4.new 8097 \
      ENV:LEGION_MODEL_DIR=/data/models/LLM \
      ENV:LEGION_MODEL=Qwen4-35B-A3B-NVFP4 \
      "ENV:LEGION_STRIP=\"--spec-draft --expert-profile --mmproj --spec --spec-depth-stop\"" \
      ENV:LEGION_NVFP4_CACHE=1 \
      --conv-disk /data/cache/conv-tier-q4
    ;;
  stop) ./legion-lane.sh 4 stop ;;
esac
