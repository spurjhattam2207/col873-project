"""Build ext/kaggle/<dir>/run.py: src/*.py and ext/*.py embedded, then the driver. usage: python ext/kaggle/mk_kernel.py c1"""
import glob, os, sys
d = f"ext/kaggle/{sys.argv[1]}"
files = {"src/" + os.path.basename(f): open(f).read() for f in sorted(glob.glob("src/*.py"))}
files |= {"ext/" + os.path.basename(f): open(f).read() for f in sorted(glob.glob("ext/*.py"))}
head = ("import os, sys\n" f"FILES = {files!r}\n"
        "for n, t in FILES.items():\n"
        "    os.makedirs('/kaggle/working/' + os.path.dirname(n), exist_ok=True)\n"
        "    if not os.path.exists('/kaggle/working/' + n):\n"
        "        open('/kaggle/working/' + n, 'w').write(t)\n"
        "sys.path.insert(0, '/kaggle/working')\n\n")
open(f"{d}/run.py", "w").write(head + open(f"{d}/driver.py").read())
