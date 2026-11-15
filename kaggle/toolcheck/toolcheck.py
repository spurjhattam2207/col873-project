import subprocess

for cmd in (["java", "-version"], ["javac", "-version"], ["node", "--version"], ["npm", "--version"]):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True)
        print(" ".join(cmd), "->", (p.stdout + p.stderr).strip().replace("\n", " | "), flush=True)
    except FileNotFoundError:
        print(" ".join(cmd), "-> missing", flush=True)
