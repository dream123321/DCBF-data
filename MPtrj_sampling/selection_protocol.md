# Cross-evaluation protocol

All seven rows enter the normalization. Random uses seed 20262003. It was selected retrospectively for the highest composite among three historical trials, each normalized separately with the six deterministic methods. This is a best-of-three baseline. For each metric orient larger values to be better (negate costs), subtract the minimum, then divide by the range. A constant column receives 0.5. Average the normalized metrics of each framework, then average the six framework scores. The figure sorts this score from high to low. Mean rank and Borda rank are secondary outputs only.

| Framework | Raw measurements | Calculation |
|---|---|---|
| DCBF | 3-body coverage ↑ | For each of 84 elements and 12 three-body coordinates, divide the number of occupied bins by the pool bin count. Average the 1,008 fractions and multiply by 100. |
| QUESTS | D ↑, OOD ↓ | 32 neighbors, cutoff 5 Å, bandwidth 0.015. Sample 25,000 selected atoms for log(sum(exp(ΔH))) using original dataset-specific seeds 204607 (DCBF), 204608 (QUESTS), 204609 (CALM), 204610 (DIRECT), 204611 (FPS), 204612 (MaxVol) and 204615 (Random). Evaluate the fraction with ΔH > 0 on 50,000 validation atoms with seed 202606 against all selected atoms. |
| CALM | pristine γ > 1 ↑, updated validation γ > 1 ↓ | Score frames before and after the reference update with the OMat24 selection tower. |
| DIRECT | coverage ↑ | Fit to the standardized pool. Average occupied fractions across 14 PCs with 50,000 bins per PC. DIRECT selection uses weighted PCA and BIRCH at threshold 0.032, followed by Ward and cluster-center selection. The number of PCs used for clustering is selected by maml. |
| MaxVol | log determinant ↑, leverage ↓ | Mean log determinant of 84 element-specific 16-dimensional Gram matrices with ridge 0.001, plus mean of the per-frame maximum validation atomic leverage. |
| FPS | maximum and mean distance ↓ | Standardize 128-D M3GNet embeddings with training-pool statistics. For each validation frame find its closest selected frame by Euclidean distance. |

The matrix is recalculated in src/evaluate.py. The formulas for normalization and sorting are in src/score.py. The plot reads ranking.csv.
