#!/bin/bash
# Superseded by S69.11: f13's empty-tier ud arm already falsified both axes f12b was built to bisect
# (the 512 GiB cap and the binary). f14 tests the gates the source names instead.
exec bash /data/work/legion/eval/f14.sh "$@"
