"""Local (Apple GPU) log-probs of the idea-A head samples under the unbiased generator. usage: python -m ext.m4_local"""
import json

from ext import fwd

fwd.m4(json.load(open("ext/ds/m4_items.json")), "results_ext/raw/m4_logprobs.jsonl", dev="mps", bs=8)
