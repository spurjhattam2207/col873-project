"""Upload the trained heads and the model card to a (private by default) Hugging Face model repo.

The token is read from the HF_TOKEN environment variable and never written anywhere.
usage: HF_TOKEN=... python scripts/hf_upload.py [--public]
"""
import os
import sys

from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
repo = f"{user}/col873-code-watermark-heads"
api.create_repo(repo, repo_type="model", private="--public" not in sys.argv, exist_ok=True)
FILES = [
    ("hf/README.md", "README.md"),
    ("results/raw/head_sft.pt", "sft/head_sft.pt"),
    ("results/raw/k3/A_head_200.pt", "idea_a_seed1/head_200.pt"),
    ("results/raw/k3c/A_s2_head_200.pt", "idea_a_seed2/head_200.pt"),
    ("results/raw/k3c/C_head_200.pt", "idea_c/head_200.pt"),
    ("results/raw/k3/ct_head_100.pt", "codetracer_style/head_100.pt"),
    ("results/raw/k3/ct_head_500.pt", "codetracer_style/head_500.pt"),
]
for local, remote in FILES:
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=repo, repo_type="model")
    print("uploaded", remote, flush=True)
print("repo", repo, "private" if api.model_info(repo).private else "public")
