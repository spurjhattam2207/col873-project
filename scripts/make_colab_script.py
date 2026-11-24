"""Build a single script for `colab exec`: embeds every file of src/ (written to /content/work/src), then the driver.
usage: python scripts/make_colab_script.py colab/mbpp_driver.py /path/to/out.py
"""
import glob
import os
import sys

files = {os.path.basename(f): open(f).read() for f in sorted(glob.glob("src/*.py"))}
head = (
    "import os, sys\n"
    f"FILES = {files!r}\n"
    "os.makedirs('/content/work/src', exist_ok=True)\n"
    "for n, t in FILES.items():\n"
    "    open('/content/work/src/' + n, 'w').write(t)\n"
    "sys.path.insert(0, '/content/work')\n\n"
)
open(sys.argv[2], "w").write(head + open(sys.argv[1]).read())
print("wrote", sys.argv[2])
