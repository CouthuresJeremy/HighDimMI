# Latent MI via Ridge CCA + KSG-1 (`lmi-cca-ksg`)

Literature baseline combining linear latent representation learning with nonparametric KSG mutual information estimation, following the Latent MI paradigm (Gowri et al., 2024) and the latent-projection KSG baseline of BMI (Czyż et al., NeurIPS 2023).

## Method

1. **Cross-fitted rank normal scores.** Across 4 folds, training coordinates are mapped to normal scores and held-out coordinates are mapped by linear interpolation of the training empirical CDF (preventing the rank-lattice leak). Tied outcomes in $Y$ are spread uniformly within their rank intervals.
2. **Inner-validated ridge CCA.** On an 80/20 split of each training fold, a grid of ridge penalties $\lambda \in \{10^{-3}, 10^{-1}, 1, 10\}$ and latent ranks $r \in \{1, 2, 4, \min(8, d_x, d_y)\}$ is evaluated via inner-validation KSG-1 MI.
3. **Held-out KSG-1.** The selected projection is refitted on the full training fold and scored on the held-out fold with Chebyshev KSG-1 ($k = 5$).
