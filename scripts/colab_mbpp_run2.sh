#!/bin/sh
# One MBPP cell per `colab exec`, result downloaded after each, up to three attempts, session created when missing.
# usage: scripts/colab_mbpp_run2.sh <driver script built by make_colab_script.py>
. "$(dirname "$0")/colab_lib.sh"
SCRIPT=$1
cd /Users/psharma/Documents/Personal/COL873/project
mkdir -p results/raw/colab
for cell in base kgw_d1.0 kgw_d2.0 kgw_d3.0 knorm_d3.0; do
  for attempt in 1 2 3; do
    [ -f results/raw/colab/mbpp_$cell.json ] && break
    ensure_session
    $C exec -s rl -f $SCRIPT --timeout 21600 --env CELLS=$cell
    $C download -s rl /content/out/colab_mbpp_$cell.json results/raw/colab/mbpp_$cell.json || true
  done
done
echo finished
