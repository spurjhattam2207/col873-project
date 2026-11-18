import json
import os
import subprocess
import sys

MODEL = "infly/OpenCoder-1.5B-Instruct"
N, BS = 5, 4
CELLS = [("base", {}), ("kgw_d3", dict(delta=3.0)), ("knorm_d3", dict(delta=3.0))]
LANG = {0: "java", 1: "js"}


def job(which):
    from transformers import AutoTokenizer, LogitsProcessorList
    from src import evalgen, kgw, multilang as ML, norm
    lang = LANG[which]
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    norm.use_lang(ML.LEXER[lang])
    vocab = norm.NormVocab(tok)
    probs, stop = ML.load_pack(lang)
    out_path = f"/kaggle/working/k4_{lang}.json"
    out = {}
    # the harness must pass the reference solutions before any model number means anything
    canon = ML.score(lang, probs, [[p["canonical"]] for p in probs])
    out["canonical"] = dict(passed=canon, summary=sum(r[0] for r in canon) / len(canon))
    print(lang, "canonical pass rate", out["canonical"]["summary"], flush=True)
    for name, p in CELLS:
        def mk(plen):
            if name == "kgw_d3":
                return LogitsProcessorList([kgw.KGWProcessor(evalgen.LAST_VOCAB, delta=p["delta"])])
            return LogitsProcessorList([norm.NormProcessor(vocab, plen, delta=p["delta"], struct_only=False)])
        mk.wants_plen = True
        gens, perf = evalgen.generate(MODEL, "humaneval", probs, stop, N, 0.2, 512, BS,
                                      make_processors=mk if name != "base" else None)
        comps = [gens[i] for i in range(len(probs))]
        res = ML.score(lang, probs, comps)
        flat = [x for r in res for x in r]
        print(lang, name, "pass@1", round(100 * sum(flat) / len(flat), 1), round(perf["seconds"]), "s", flush=True)
        out[name] = dict(params=p, gens=comps, passed=res, perf=perf, n=N, ids=[pr["id"] for pr in probs])
        json.dump(out, open(out_path, "w"))


if len(sys.argv) > 1 and sys.argv[1] == "job":
    job(int(sys.argv[2]))
else:
    ps = [subprocess.Popen([sys.executable, __file__, "job", str(g)], env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g)})
          for g in (0, 1)]
    print("exit codes", [p.wait() for p in ps])
