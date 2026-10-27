#!/bin/sh
# usage: scripts/push_kernel.sh <kernel dir under kaggle/>
# kernels are single files: paste src/evalgen.py (minus its __main__ guard) and src/kgw.py in front of the driver
set -e
d=kaggle/$1
{ sed '/^if __name__/,$d' src/evalgen.py; cat src/kgw.py src/head.py src/headwm.py; echo "kgw = sys.modules[__name__]"; sed "/^from src import/d" src/keyed.py; cat "$d/driver.py"; } > "$d/run.py"
.venv/bin/kaggle kernels push -p "$d"
