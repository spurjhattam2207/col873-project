"""Local (Apple GPU) fallback for the M1 forward passes. usage: python -m ext.m1_local m1_gen|m1_proxy"""
import sys

from ext import common as C, fwd

mode = sys.argv[1]
fwd.m1(mode, C.read_gz("results_ext/raw/texts.jsonl.gz"), f"results_ext/raw/{mode}_local.jsonl", dev="mps", bs=int(sys.argv[2]) if len(sys.argv) > 2 else 8)
