"""Build kaggle/<dir>/run.py: every file in src/ embedded and written out, then the driver. Keeps modules separate (kgw and norm both define ctx_seed).

usage: python scripts/make_pkg_kernel.py <kernel dir under kaggle/>   (then kaggle kernels push -p kaggle/<dir>)
"""
import glob
import os
import sys

d = f"kaggle/{sys.argv[1]}"
files = {os.path.basename(f): open(f).read() for f in sorted(glob.glob("src/*.py"))}
extra = {n: open(f"{d}/{n}").read() for n in ("inputs.json",) if os.path.exists(f"{d}/{n}")}  # data the driver reads from /kaggle/working
head = (
    "import os, sys\n"
    f"FILES = {files!r}\n"
    "os.makedirs('/kaggle/working/src', exist_ok=True)\n"
    "for n, t in FILES.items():\n"
    "    if not os.path.exists('/kaggle/working/src/' + n):  # the two job processes re-run this header\n"
    "        open('/kaggle/working/src/' + n, 'w').write(t)\n"
    f"for n, t in {extra!r}.items():\n"
    "    open('/kaggle/working/' + n, 'w').write(t)\n"
    "sys.path.insert(0, '/kaggle/working')\n\n"
)
open(f"{d}/run.py", "w").write(head + open(f"{d}/driver.py").read())
print("wrote", f"{d}/run.py")
