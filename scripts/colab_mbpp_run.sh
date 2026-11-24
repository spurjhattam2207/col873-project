#!/bin/sh
# One cell per `colab exec`, result downloaded after each, one retry on a lost connection or lost session.
# usage: scripts/colab_mbpp_run.sh <driver script built by make_colab_script.py>
C=$HOME/.venvs/colab-cli/bin/colab
SCRIPT=$1
cd /Users/psharma/Documents/Personal/COL873/project
mkdir -p results/raw/colab
for cell in base kgw_d1.0 kgw_d2.0 kgw_d3.0 knorm_d3.0; do
  for attempt in 1 2; do
    [ -f results/raw/colab/mbpp_$cell.json ] && break
    $C status -s rl >/dev/null 2>&1 || $C new -s rl --gpu T4
    $C exec -s rl -f $SCRIPT --timeout 21600 --env CELLS=$cell
    $C download -s rl /content/out/colab_mbpp_$cell.json results/raw/colab/mbpp_$cell.json || true
  done
done
echo finished
