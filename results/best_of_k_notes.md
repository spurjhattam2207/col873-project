# Best-of-k selection: what it buys and what it costs

Setup: the K1 cells hold 10 samples per problem. We deliver one sample per problem, chosen by watermark strength, never by the tests. `clean` takes the highest clean z; `robust` takes the highest min(clean z, z after strip+rename+black), i.e. the defender simulates the combined attack when choosing. Floor 5 for every method. Tables: `results/best_of_k_floor5.md` (AUROC with CIs), `results/pass_ci.md` (pass@1 with paired differences).

## Result

- AUROC vs human rises a lot. KGW d3: clean 0.751 to 0.873 (clean pick), combo 0.630 to 0.745 (robust pick). KGW-norm d3 structural: clean 0.680 to 0.810, combo 0.657 to 0.785. KGW-norm d4 structural: combo 0.690 to 0.822, with every attack at or above 0.82. KGW d2: clean 0.693 to 0.839, combo 0.603 to 0.731. Bootstrap CIs of selected and unselected rows do not overlap on clean and combo.
- It is not free. Paired change in pass@1 (selected minus unselected, same problems): KGW-norm d3 structural -4.6 [-8.8, -0.9] (clean pick), -5.8 [-9.8, -2.0] (robust pick); KGW-norm d3 all-token -4.0 [-7.8, -0.8] (clean) and [-8.3, +0.4] (robust); KGW d3 -1.4 to -3.2 and KGW d2 +0.9 to -2.7 with intervals that include zero. Higher-z samples are slightly lower quality because more of their tokens were pushed to the green side.
- Exchange rate. Raising KGW delta from 2 to 3 gains 0.058 clean AUROC for 9.2 points of pass@1, about 0.006 per point. Clean-pick selection on KGW-norm d3 structural gains 0.130 for 4.6 points, about 0.028 per point, roughly four times better. Under the combined attack the robust pick gains 0.128 for 5.8 points, about 0.022 per point, against 0.02 gained for 9.2 points when raising KGW delta (0.002 per point).
- Structural scoring keeps its robustness after selection: KGW-norm d3 structural retention (combo over clean AUROC, above 0.5) is 0.785-0.5 over 0.802-0.5, about 0.94; KGW d3 robust is 0.745-0.5 over 0.828-0.5, about 0.75.

## Cost and caveats

- Compute: k = 10 generations per delivered sample. This is a detection-for-compute trade, not a free improvement.
- Selection is tuned against the combined attack on the same 164 problems that are scored. In-sample numbers are optimistic. The held-out check is the Llama paraphrase attack on the selected programs (K2b), which uses an attack the selection never saw.
- One key, one seed. The 5-key variance run is K8.
- Floor 5 for all methods; at the primary floor 20 structural scoring loses most samples (see `results/robustness_k1.md`), so the primary-convention numbers are lower.

## Under the primary floor of 20 (results/best_of_k_floor20.md)

Selection helps every method under the primary convention too, but the ranking of methods changes with the floor.

- KGW d3: clean 0.742 to 0.859, combo 0.638 to 0.759 (robust pick, pass 47.6). KGW d2: clean 0.691 to 0.826, combo 0.613 to 0.739 (robust, pass 54.9).
- KGW-norm struct d3: clean 0.588 to 0.686, combo 0.583 to 0.673 (robust, pass 58.5 against 57.6 unselected). KGW-norm struct d4: combo 0.596 to 0.702 (robust, pass 45.7 against 48.8).
- At floor 5 structural KGW-norm beats KGW under the combined attack at matched pass (0.785 at 51.8 against 0.745 at 46.3 and 0.731 at 56.1). At floor 20 it does not: KGW d3 robust reaches 0.759 at 47.6, KGW-norm d4 robust 0.702 at 45.7. Cause: structural scoring has few distinct pairs per sample, and the 20-pair floor sets most of them to z = 0 before selection can help. The claim that norm seeding beats KGW therefore holds at floor 5, where the human false positive rate at z above 4 was 0 of 164 for both methods, and does not hold at floor 20.
- Both floors are reported. We do not pick the floor after seeing the ranking: floor 20 was fixed as the primary convention before any norm result existed, and floor 5 was added as the second table for all methods.

## Scaling with k (results/selection_scaling.md, results/fig_selection_scaling.png)

Subsampling the 10 samples per problem to k and averaging over 30 random subsets (robust pick, floor 5): KGW-norm struct d3 goes from combo AUROC 0.657 (k=1, pass 57.7) to 0.729 at k=3 (pass 56.0), 0.754 at k=5 (55.1), 0.785 at k=10 (51.8). KGW d3 goes from 0.630 (k=1, pass 49.9) to 0.697 at k=3 (48.1), 0.720 at k=5 (47.4), 0.746 at k=10 (46.0). Most of the gain arrives early: k=3 buys about +0.07 combo AUROC for about -1.7 pass@1 points at 3x generation; k=5 about +0.10 for -2.6. The curve flattens, so k=3 to 5 is the practical operating point and k=10 is the upper end we measured.

## Held-out check: the Llama paraphrase of the selected programs (results/paraphrase_selected.md)

Negative. Selection tuned against strip+rename+black does not carry over to an LLM paraphrase: AUROC vs paraphrased human is 0.543 to 0.589 for the selected KGW-norm struct and all, 0.541 to 0.578 for the selected KGW cells (floor 20 and 5), against 0.51 to 0.57 for the unselected programs; every interval overlaps. Cause: the paraphrase keeps only about two thirds of norm pairs (half of KGW pairs) and adds new green-at-chance pairs, so a larger z on the original text is diluted the same way for a selected sample as for an unselected one. The in-sample gains reported above are therefore gains against the simulated edits only.

## Paraphrase in the selection loop does not generalise (results/paraphrase_loop_picks.md, results/paraphrase_heldout.md)

Selecting among 5 candidates by min(clean, combined-attack, paraphrase-A z) raises the paraphrase-A AUROC in-sample (KGW-norm struct d3 0.563 to 0.680; KGW d3 0.564 to 0.641) at a small pass@1 cost. On a held-out paraphrase (different prompt, temperature 0.7) of the same picks, every pick type scores AUROC 0.49 to 0.55 and the paired difference of para5 over the unselected and robust5 picks is inside noise (KGW-norm +0.004 [-0.036, +0.047] and +0.019 [-0.026, +0.061] at floor 5; KGW +0.008 and -0.014). Cause: the in-sample gain fits the particular stochastic paraphrase generated for each candidate; a different rewrite of the picked program does not preserve those pairs. No method we built survives an LLM paraphrase.
