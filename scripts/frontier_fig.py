"""Selection moves the operating point: unselected KGW (delta 1, 2, 3) against best-of-k points built on KGW delta 1 and 2.

All numbers are read from tables already produced (results/rl_select.md for KGW delta 1 and 2 at k = 1, 3, 5, 10; results/iso_pass.md
floor 5 for the unselected delta 3 point). Floor 5, default key, HumanEval. usage: python scripts/frontier_fig.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# (pass@1, clean AUROC, combined-attack AUROC) from the tables
unsel = {"d=1": (66.1, 0.626, 0.574), "d=2": (58.5, 0.695, 0.605), "d=3": (49.6, 0.745, 0.609)}
sel = {"d=1": {3: (64.1, 0.671, 0.637), 5: (62.6, 0.694, 0.662), 10: (61.6, 0.716, 0.688)},
       "d=2": {3: (57.6, 0.736, 0.672), 5: (56.9, 0.755, 0.700), 10: (56.5, 0.780, 0.731)}}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharex=True)
for a, col, title in ((ax[0], 1, "clean"), (ax[1], 2, "combined attack")):
    xs = [v[0] for v in unsel.values()]
    a.plot(xs, [v[col] for v in unsel.values()], "o-", color="grey", label="KGW, no selection (delta 1, 2, 3)")
    for (k, v), c in zip(unsel.items(), ["grey"] * 3):
        a.annotate(k, (v[0], v[col]), textcoords="offset points", xytext=(4, -10), fontsize=7, color="grey")
    for (name, pts), c in zip(sel.items(), ["tab:blue", "tab:orange"]):
        base = unsel[name]
        xs = [base[0]] + [p[0] for p in pts.values()]
        ys = [base[col]] + [p[col] for p in pts.values()]
        a.plot(xs, ys, "*-", color=c, label=f"KGW {name} with best-of-k (k = 1, 3, 5, 10)")
        for k, p in pts.items():
            a.annotate(f"k={k}", (p[0], p[col]), textcoords="offset points", xytext=(4, 3), fontsize=7, color=c)
    a.set_xlabel("pass@1 (HumanEval)")
    a.set_title(title)
    a.axhline(0.5, color="lightgrey", lw=0.6, ls="--")
ax[0].set_ylabel("AUROC vs human (floor 5)")
ax[0].legend(frameon=False, fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig("results/fig_frontier.png", dpi=160)
print("saved")
