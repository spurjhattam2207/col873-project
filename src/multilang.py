"""HumanEvalPack Java and JavaScript: problems, stop words and execution.

The prompt ends inside the function, so a program is prompt + completion + the closing brace(s) + the
dataset's test. Completions are cut at the end of the method, the same way evalgen cuts Python.
Java is compiled with javac and run with java; JavaScript runs under node with console.assert made to throw
(node only prints a failed console.assert and still exits 0).
"""
import os
import subprocess
import tempfile

STOP = {
    "java": ["\n    }\n", "\n    public", "\n    private", "\n    static", "\n    /**", "\n}"],
    "js": ["\n}", "\nconst ", "\nfunction", "\nconsole", "\n//", "\n/*"],
}
CLOSE = {"java": "\n    }\n}\n", "js": "\n}\n"}
LEXER = {"java": "java", "js": "javascript"}  # names for norm.use_lang
JS_PRELUDE = 'console.assert = (c) => { if (!c) throw new Error("assert"); };\n'


def load_pack(lang, limit=None):
    from datasets import load_dataset
    from src.evalgen import cut_at_stop
    ds = load_dataset("bigcode/humanevalpack", lang, split="test")
    probs = [dict(id=d["task_id"], prompt=d["prompt"], entry=d["entry_point"], test=d["test"],
                  canonical=cut_at_stop(d["canonical_solution"], STOP[lang])) for d in ds]
    return (probs[:limit] if limit else probs), STOP[lang]


def program(lang, prob, completion):
    pre = JS_PRELUDE if lang == "js" else ""
    return pre + prob["prompt"] + completion + CLOSE[lang] + "\n" + prob["test"] + "\n"


def run_one(lang, src, timeout=30):
    with tempfile.TemporaryDirectory() as d:
        try:
            if lang == "java":
                open(os.path.join(d, "Main.java"), "w").write(src)
                c = subprocess.run(["javac", "Main.java"], cwd=d, capture_output=True, timeout=timeout)
                if c.returncode:
                    return False
                return subprocess.run(["java", "-cp", d, "Main"], capture_output=True, timeout=timeout).returncode == 0
            open(os.path.join(d, "main.js"), "w").write(src)
            return subprocess.run(["node", "main.js"], cwd=d, capture_output=True, timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired:
            return False


def score(lang, probs, comps, workers=4):
    """comps[i] is the list of completions for probs[i]. Returns pass flags."""
    from concurrent.futures import ThreadPoolExecutor
    jobs = [(i, j) for i in range(len(probs)) for j in range(len(comps[i]))]
    with ThreadPoolExecutor(workers) as ex:
        ok = list(ex.map(lambda ij: run_one(lang, program(lang, probs[ij[0]], comps[ij[0]][ij[1]])), jobs))
    res = [[None] * len(c) for c in comps]
    for (i, j), o in zip(jobs, ok):
        res[i][j] = o
    return res
