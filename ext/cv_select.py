"""Best-of-10 robust pick made with the model-aware statistic (z_cv with the function header) and detected with it, against the
plain pick detected with plain z. KGW d1, d2, d3, floor 20 and 5, AUROC vs human with paired bootstrap over problems, pass@1.
usage: python -m ext.cv_select > results_ext/cv_select.md
"""
import numpy as np

from ext import common as C, core
from ext.cv_eval import index, matrix

n = 164


def main():
    idxs = core.boot_idx()
    print("# Selection with the model-aware statistic\n")
    print("Robust pick = argmax over 10 samples of min(z_clean, z_combo), using plain z (as in the report) or z_cv with the function header; each pick is detected with the "
          "statistic it was selected with. AUROC vs human, 95% bootstrap over problems; difference paired.\n")
    for floor in (20, 5):
        print(f"\n## Floor {floor}\n\n| cell | stat | pass@1 | clean AUROC | combo AUROC | cv - plain clean | cv - plain combo |\n|---|---|---|---|---|---|---|")
        for cell in ("kgw_d1.0", "kgw_d2.0", "kgw_d3.0"):
            passed = np.array(C.k1_cell(cell)["passed"], float)
            res = {}
            for tag in (None, "p"):
                S = {a: matrix(index[cell][a], tag, floor) for a in ("identity", "combo")}
                H = {a: matrix(index["human"][a], tag, floor)[:, 0] for a in S}
                pk = np.minimum(S["identity"], S["combo"]).argmax(1)
                res[tag] = ({a: S[a][np.arange(n), pk] for a in S}, H, 100 * passed[np.arange(n), pk].mean())
            out = []
            for tag, nm in ((None, "plain"), ("p", "z_cv prompt")):
                P, H, p1 = res[tag]
                row = [f"{C.auroc(P[a], H[a]):.3f}" for a in ("identity", "combo")]
                if tag == "p":
                    for a in ("identity", "combo"):
                        d = lambda ix: C.auroc(P[a][ix], H[a][ix]) - C.auroc(res[None][0][a][ix], res[None][1][a][ix])
                        bs = [d(ix) for ix in idxs]
                        row.append(f"{d(np.arange(n)):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
                else:
                    row += ["", ""]
                print(f"| {cell} | {nm} | {p1:.1f} | " + " | ".join(row) + " |", flush=True)


if __name__ == "__main__":
    main()
