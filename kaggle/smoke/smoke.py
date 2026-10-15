import subprocess, sys
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
import urllib.request
try:
    urllib.request.urlopen("https://huggingface.co", timeout=10)
    print("hf reachable")
except Exception as e:
    print("hf unreachable", e)
