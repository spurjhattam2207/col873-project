"""Score the attacked bodies saved by attack_eval.py with another detector (no re-attacking).

usage: python scripts/attack_rescore.py --detector head:results/raw/grpo_run1/ckpt.pt --tag rl1det \
           results/raw/attack_he_human.json results/raw/attack_he_base.json ...
writes results/raw/attack_he_<tag>_<source>.json in the same schema, bodies dropped.
"""
import argparse
import json
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from attack_eval import ATTACKS, make_detector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--min-tok", type=int, default=None, help="override the 20-position floor (secondary analysis)")
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("infly/OpenCoder-1.5B-Instruct", trust_remote_code=True)
    if a.min_tok is not None:
        import attack_eval
        attack_eval.MIN_TOK = a.min_tok
    det = make_detector(a.detector, tok)
    for f in a.files:
        d = json.load(open(f))
        for atk in ATTACKS:
            for row in d["attacks"][atk]:
                for x in row:
                    x["z"], x["n"] = det(x["body"]) if x["body"] is not None else (0.0, 0)
                    del x["body"]
        d["detector"], d["stored_z"] = a.detector, None
        out = f.replace("attack_he_", f"attack_he_{a.tag}_")
        json.dump(d, open(out, "w"))
        print(out, flush=True)


if __name__ == "__main__":
    main()
