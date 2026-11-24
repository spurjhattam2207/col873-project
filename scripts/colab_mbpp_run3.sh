#!/bin/sh
# MBPP cells given on the command line, one per `colab exec`, downloaded after each, up to three attempts.
# usage: scripts/colab_mbpp_run3.sh <driver script> kgw_d2.5 knorm_d2.0 ...
. "$(dirname "$0")/colab_lib.sh"
SCRIPT=$1
shift
cd /Users/psharma/Documents/Personal/COL873/project
mkdir -p results/raw/colab
for cell in "$@"; do
  for attempt in 1 2 3; do
    [ -f results/raw/colab/mbpp_$cell.json ] && break
    ensure_session
    $C exec -s rl -f $SCRIPT --timeout 21600 --env CELLS=$cell
    $C download -s rl /content/out/colab_mbpp_$cell.json results/raw/colab/mbpp_$cell.json || true
  done
done
echo finished
