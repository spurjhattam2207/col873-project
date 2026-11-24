#!/bin/sh
# Ten samples per problem from the 200-step heads of idea A seeds 3 and 4 on Colab. Each head is split into 40 MB pieces,
# uploaded piece by piece into an existing folder, and reassembled by the driver. One head per exec, download after each.
# usage: scripts/colab_rl_gen_run3.sh <driver script built by make_colab_script.py>
. "$(dirname "$0")/colab_lib.sh"
SCRIPT=$1
cd /Users/psharma/Documents/Personal/COL873/project
mkdir -p results/raw/k10b
TMP=${TMPDIR:-/tmp}/colab_parts
for seed in 3 4; do
  name=A_s${seed}_200
  for attempt in 1 2 3; do
    [ -f results/raw/k10b/rlgen_$name.json ] && break
    ensure_session
    echo 'import os; os.makedirs("/content/parts", exist_ok=True)' | $C exec -s rl --timeout 120
    rm -rf "${TMP:?}" && mkdir -p "$TMP"
    split -b 40m results/raw/k3d/A_s${seed}_head_200.pt "$TMP/$name.part_"
    for piece in "$TMP"/$name.part_*; do $C upload -s rl "$piece" /content/parts/$(basename "$piece"); done
    $C exec -s rl -f $SCRIPT --timeout 21600 --env HEAD_NAME=$name --env HEAD_PATH=/content/$name.pt
    $C download -s rl /content/out/rlgen_$name.json results/raw/k10b/rlgen_$name.json || true
  done
done
echo finished
