#!/bin/sh
# Ten samples per problem from the 200-step heads of idea A seeds 3 and 4 on Colab; one head per exec, download after each.
# usage: scripts/colab_rl_gen_run2.sh <driver script built by make_colab_script.py>
. "$(dirname "$0")/colab_lib.sh"
SCRIPT=$1
cd /Users/psharma/Documents/Personal/COL873/project
mkdir -p results/raw/k10b
for seed in 3 4; do
  name=A_s${seed}_200
  for attempt in 1 2 3; do
    [ -f results/raw/k10b/rlgen_$name.json ] && break
    ensure_session
    $C upload -s rl results/raw/k3d/A_s${seed}_head_200.pt /content/$name.pt
    $C exec -s rl -f $SCRIPT --timeout 21600 --env HEAD_NAME=$name --env HEAD_PATH=/content/$name.pt
    $C download -s rl /content/out/rlgen_$name.json results/raw/k10b/rlgen_$name.json || true
  done
done
echo finished
